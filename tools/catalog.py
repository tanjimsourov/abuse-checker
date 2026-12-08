"""Durable, hash-bound visual catalog and strict human review policy (SQLite)."""
from __future__ import annotations
import csv
import json
import os
import sqlite3
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from check_content import sha, write

REVIEW_FIELDS = ['asset_id','decision','reviewer','scope','reason','policy_version']
DECISIONS = {'APPROVED','CONFIRMED_EXPLICIT','PENDING'}
STATES = {'complete','partial','error'}

@contextmanager
def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=30)
    c.row_factory = sqlite3.Row
    try:
        c.execute('PRAGMA journal_mode=WAL')
        c.execute('PRAGMA synchronous=FULL')
        with c:
            yield c
    finally:
        c.close()


def event_schema(c):
    c.execute('''CREATE TABLE IF NOT EXISTS events(
        event_id TEXT PRIMARY KEY, asset_id TEXT NOT NULL, signature TEXT NOT NULL,
        stage TEXT NOT NULL, status TEXT NOT NULL, finished_ns INTEGER NOT NULL,
        payload TEXT NOT NULL, gpu TEXT NOT NULL)''')
    c.execute('CREATE INDEX IF NOT EXISTS event_lookup ON events(asset_id,signature,stage,finished_ns)')


def init_master(c):
    event_schema(c)
    c.executescript('''CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS assets(asset_id TEXT PRIMARY KEY, reporting_group INTEGER NOT NULL);
    CREATE TABLE IF NOT EXISTS paths(path TEXT PRIMARY KEY, asset_id TEXT, size INTEGER,
        mtime_ns INTEGER, state TEXT NOT NULL, error TEXT);
    CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, asset_id TEXT NOT NULL,
        policy_version TEXT NOT NULL, decision TEXT NOT NULL, reviewer TEXT NOT NULL,
        scope TEXT NOT NULL, reason TEXT NOT NULL, reviewed_ns INTEGER NOT NULL);
    CREATE INDEX IF NOT EXISTS review_lookup ON reviews(asset_id,policy_version,id);
    CREATE INDEX IF NOT EXISTS paths_asset ON paths(asset_id,state);
    CREATE TABLE IF NOT EXISTS merge_offsets(worker TEXT PRIMARY KEY,last_rowid INTEGER NOT NULL);
    ''')


def set_setting(c,key,value):
    c.execute('INSERT INTO settings VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value',(key,str(value)))


def setting(c,key,default=None):
    row=c.execute('SELECT value FROM settings WHERE key=?',(key,)).fetchone()
    return row[0] if row else default


def fingerprint(path):
    p=Path(path)
    before=p.stat()
    digest=sha(p)
    after=p.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino,before.st_dev)!=(after.st_size,after.st_mtime_ns,after.st_ino,after.st_dev):
        raise ValueError('File changed during hashing')
    return digest,after.st_size,after.st_mtime_ns


def inventory(c, source, files, group_size=1000, verify=False):
    if group_size<1: raise ValueError('Reporting group size must be positive')
    source=str(Path(source).resolve())
    if setting(c,'source',source)!=source:
        raise ValueError('This database belongs to a different source; use a separate reports directory')
    if int(setting(c,'group_size',group_size))!=group_size:
        raise ValueError('Reporting group size cannot change in an existing database')
    set_setting(c,'source',source);set_setting(c,'group_size',group_size)
    old={r['path']:dict(r) for r in c.execute('SELECT * FROM paths')}
    c.execute("UPDATE paths SET state='missing',error='Source not found in current inventory'")
    count=c.execute('SELECT COUNT(*) FROM assets').fetchone()[0]
    for path in files:
        p=str(Path(path).resolve());prev=old.get(p)
        try:
            st=Path(p).stat()
            if not verify and prev and prev['state']=='active' and prev['asset_id'] and (prev['size'],prev['mtime_ns'])==(st.st_size,st.st_mtime_ns):
                digest,size,mtime=prev['asset_id'],st.st_size,st.st_mtime_ns
            else:
                digest,size,mtime=fingerprint(p)
            if not c.execute('SELECT 1 FROM assets WHERE asset_id=?',(digest,)).fetchone():
                c.execute('INSERT INTO assets VALUES(?,?)',(digest,count//group_size+1));count+=1
            values=(p,digest,size,mtime,'active',None)
        except (OSError,ValueError) as exc:
            values=(p,prev['asset_id'] if prev else None,prev['size'] if prev else None,prev['mtime_ns'] if prev else None,'error',str(exc))
        c.execute('''INSERT INTO paths VALUES(?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET
            asset_id=excluded.asset_id,size=excluded.size,mtime_ns=excluded.mtime_ns,state=excluded.state,error=excluded.error''',values)


def integrity(row):
    if row['state']!='active': return row['state']
    try:
        st=Path(row['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(row['size'],row['mtime_ns']):return 'changed'
    except OSError:return 'missing'
    return 'matching_attributes'


def partition(asset_id,count):
    return int(asset_id,16)%count


def latest(c,asset,sig,stage='visual'):
    row=c.execute('''SELECT * FROM events WHERE asset_id=? AND signature=? AND stage=?
        ORDER BY finished_ns DESC,event_id DESC LIMIT 1''',(asset,sig,stage)).fetchone()
    if row is None:return None
    return {**dict(row),'payload':json.loads(row['payload'])}


def attempts(c,asset,sig,stage='visual'):
    return c.execute('SELECT COUNT(*) FROM events WHERE asset_id=? AND signature=? AND stage=?',(asset,sig,stage)).fetchone()[0]


def append_event(c,asset,sig,stage,status,payload,gpu,event_id=None,finished_ns=None):
    import uuid
    if status not in STATES:raise ValueError('Invalid stage status')
    c.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?,?)',(event_id or uuid.uuid4().hex,asset,sig,stage,status,finished_ns if finished_ns is not None else time.time_ns(),json.dumps(payload,ensure_ascii=False),str(gpu)))


def merge(c, worker_files):
    """Incrementally merge immutable attempts; do not import worker reviews."""
    for path in sorted(worker_files):
        path=Path(path)
        if not path.is_file():continue
        w=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=30)
        try:
            if not w.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone():continue
            row=c.execute('SELECT last_rowid FROM merge_offsets WHERE worker=?',(path.name,)).fetchone()
            offset=row[0] if row else 0
            cursor=w.execute('SELECT rowid,event_id,asset_id,signature,stage,status,finished_ns,payload,gpu FROM events WHERE rowid>? ORDER BY rowid',(offset,))
            for rows in iter(lambda:cursor.fetchmany(512),[]):
                c.executemany('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?,?,?)',[r[1:] for r in rows])
                offset=rows[-1][0]
            c.execute('INSERT INTO merge_offsets VALUES(?,?) ON CONFLICT(worker) DO UPDATE SET last_rowid=excluded.last_rowid',(path.name,offset))
        finally:w.close()


def current_review(c,asset,policy):
    r=c.execute('SELECT * FROM reviews WHERE asset_id=? AND policy_version=? ORDER BY id DESC LIMIT 1',(asset,policy)).fetchone()
    return dict(r) if r else None


def import_reviews(c,csv_path,policy):
    """Validate the entire import before inserting any audit rows."""
    validated=[];seen=set()
    with Path(csv_path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or not set(REVIEW_FIELDS)<=set(reader.fieldnames) or len(reader.fieldnames)!=len(set(reader.fieldnames)):
            raise ValueError('Review CSV requires unique columns: '+','.join(REVIEW_FIELDS))
        for n,row in enumerate(reader,2):
            if None in row:raise ValueError(f'Row {n}: extra columns')
            a={k:(row.get(k) or '').strip() for k in REVIEW_FIELDS}
            if not all(a.values()) or a['decision'] not in DECISIONS or a['policy_version']!=policy:
                raise ValueError(f'Row {n}: missing fields, invalid decision or mismatched policy')
            if a['asset_id'] in seen:raise ValueError(f'Row {n}: duplicate asset decision')
            seen.add(a['asset_id'])
            if a['decision']=='APPROVED' and a['scope']!='full_video_and_audio':
                raise ValueError(f'Row {n}: approval requires full_video_and_audio')
            paths=list(c.execute("SELECT * FROM paths WHERE asset_id=? AND state='active'",(a['asset_id'],)))
            matched=False
            for p in paths:
                if integrity(p)!='matching_attributes':continue
                try:
                    if fingerprint(p['path'])[0]!=a['asset_id']:
                        raise ValueError('Media bytes do not match inventory; run --verify-hashes')
                    matched=True
                except OSError as exc:raise ValueError(f'Row {n}: source cannot be read') from exc
            if not matched:raise ValueError(f'Row {n}: no matching current media bytes')
            validated.append(a)
    for a in validated:
        c.execute('INSERT INTO reviews(asset_id,policy_version,decision,reviewer,scope,reason,reviewed_ns) VALUES(?,?,?,?,?,?,?)',
                  (a['asset_id'],policy,a['decision'],a['reviewer'],a['scope'],a['reason'],time.time_ns()))
    return len(validated)


def record_status(source_integrity, visual, review):
    if source_integrity!='matching_attributes':return 'INCOMPLETE'
    if review and review['decision']=='CONFIRMED_EXPLICIT':return 'RED_CONFIRMED'
    if not visual or visual['status']!='complete':return 'INCOMPLETE'
    payload=visual['payload']
    if payload.get('status')!='complete' or payload.get('review_status') not in ('ORANGE_REVIEW','UNVERIFIED_NO_FLAG'):return 'INCOMPLETE'
    if review and review['decision']=='APPROVED' and review['scope']=='full_video_and_audio':return 'GREEN_REVIEWED'
    if visual['payload'].get('findings') or visual['payload'].get('review_status')=='ORANGE_REVIEW':return 'ORANGE_REVIEW'
    if visual['payload'].get('review_status')=='UNVERIFIED_NO_FLAG':return 'UNVERIFIED_NO_FLAG'
    return 'INCOMPLETE'


def pending(c,sig,max_attempts,retry_errors,gpu_count,limit=None):
    jobs=[[] for _ in range(gpu_count)]
    for asset in c.execute('SELECT * FROM assets ORDER BY reporting_group,asset_id'):
        aid=asset['asset_id']
        paths=[dict(p) for p in c.execute("SELECT * FROM paths WHERE asset_id=? AND state='active' ORDER BY path",(aid,)) if integrity(p)=='matching_attributes']
        if not paths:continue
        visual=latest(c,aid,sig)
        n=attempts(c,aid,sig)
        # A deliberately incomplete coverage configuration is not looped endlessly.
        visual_budget=0 if visual and visual['status'] in ('complete','partial') else max(0,max_attempts-n)
        if visual and visual['status']=='error' and retry_errors:visual_budget=max(visual_budget,1)
        if visual and visual['status']=='partial' and retry_errors:visual_budget=1
        if not visual_budget:continue
        i=partition(aid,gpu_count)
        if limit is not None and len(jobs[i])>=limit:continue
        jobs[i].append({'asset_id':aid,'reporting_group':asset['reporting_group'],'paths':paths,
                        'visual_budget':visual_budget})
    return jobs


def safe_cell(v):
    # Protect spreadsheet import from formula injection, including leading whitespace.
    if isinstance(v,str):
        v=''.join(ch for ch in v if ord(ch)>=32 or ch in '\t\n\r')
        if v.lstrip().startswith(('=','+','-','@')) or v.startswith(('\t','\r','\n')):v="'"+v
        return v
    return v


@contextmanager
def atomic_text(path,encoding='utf-8'):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name+'.')
    try:
        with os.fdopen(fd,'w',encoding=encoding,newline='') as f:yield f
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def export(c,out,sig,policy,finished=True):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import PatternFill
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    fields=['asset_id','source','reporting_group','source_integrity','visual_status','content_status','playback_eligible','finding_count','findings','error','policy_version','reviewer','decision']
    colors={'GREEN_REVIEWED':'DCF0DC','RED_CONFIRMED':'F6C4C4','ORANGE_REVIEW':'FFE2A6','UNVERIFIED_NO_FLAG':'E2E8F0','INCOMPLETE':'F5C6CB'}
    relative_root = Path(setting(c,'source')) if setting(c,'report_relative_sources')=='yes' else None
    counts=Counter();stage_counts=Counter();group_counts={};review_ids=set();unique=set();active_unique=set()
    book=Workbook(write_only=True);sheet=book.create_sheet('Content review');sheet.freeze_panes='A2';sheet.append(fields)
    with (atomic_text(out/'catalog.jsonl') as jf,
          atomic_text(out/'unified_review.json') as summary_json,
          atomic_text(out/'unified_review.csv','utf-8-sig') as cf,
          atomic_text(out/'review_template.csv','utf-8-sig') as rf):
        summary_json.write('[')
        first_row=True
        cw=csv.DictWriter(cf,fieldnames=fields);cw.writeheader()
        rw=csv.DictWriter(rf,fieldnames=REVIEW_FIELDS);rw.writeheader()
        for p in c.execute('SELECT paths.*,assets.reporting_group FROM paths LEFT JOIN assets USING(asset_id) ORDER BY reporting_group,path'):
            aid=p['asset_id'];check=integrity(p);v=latest(c,aid,sig) if aid and sig else None
            review=current_review(c,aid,policy) if aid else None
            status=record_status(check,v,review)
            # Attribute reuse is safe for scheduling, not for publishing approval.
            if status=='GREEN_REVIEWED':
                try:
                    if fingerprint(p['path']) != (aid,p['size'],p['mtime_ns']):
                        check='changed'
                except ValueError:
                    check='changed'
                except FileNotFoundError:
                    check='missing'
                except OSError:
                    check='error'
                status=record_status(check,v,review)
            counts[status]+=1
            group=str(p['reporting_group'] or 'unassigned');group_counts.setdefault(group,Counter())[status]+=1
            vs=v['status'] if v else 'pending';stage_counts[vs]+=1
            payload=v['payload'] if v else {}
            if aid:unique.add(aid)
            if aid and check=='matching_attributes':active_unique.add(aid)
            display = Path(p['path']).relative_to(relative_root).as_posix() if relative_root else p['path']
            entry={'asset_id':aid,'source':display,'reporting_group':p['reporting_group'],'source_integrity':check,
                   'source_size':p['size'],'source_mtime_ns':p['mtime_ns'],'source_error':p['error'],
                   'analysis':{'visual':{'status':vs,'signature':sig,'attempts':attempts(c,aid,sig) if aid and sig else 0,
                      'result':payload or None}},
                   'review':review,'policy_version':policy,'content_status':status,'playback_eligible':status=='GREEN_REVIEWED'}
            # A successful result is reusable by hash, not evidence that all paths are current.
            jf.write(json.dumps(entry,ensure_ascii=False)+'\n')
            hits=payload.get('findings',[])
            flat=dict(asset_id=aid,source=display,reporting_group=p['reporting_group'],source_integrity=check,visual_status=vs,
                      content_status=status,playback_eligible=status=='GREEN_REVIEWED',finding_count=len(hits),
                      findings=json.dumps(hits,ensure_ascii=False),error=p['error'] or payload.get('error',''),
                      policy_version=policy,reviewer=review['reviewer'] if review else '',decision=review['decision'] if review else '')
            # Use the same columns as CSV, but preserve native findings and booleans.
            summary_json.write('\n' if first_row else ',\n')
            summary_json.write(json.dumps({**flat,'findings':hits},ensure_ascii=False))
            first_row=False
            cw.writerow({k:safe_cell(v) for k,v in flat.items()})
            cells=[]
            for k in fields:
                value=safe_cell(flat[k]);value=value[:32000] if isinstance(value,str) else value
                cell=WriteOnlyCell(sheet,value=value);cell.fill=PatternFill('solid',fgColor=colors[status]);cells.append(cell)
            sheet.append(cells)
            if aid and check=='matching_attributes' and aid not in review_ids:
                review_ids.add(aid);rw.writerow({'asset_id':aid,'policy_version':policy})
        summary_json.write('\n]\n')
    tmp=out/'.unified_review.tmp.xlsx'
    try:book.save(tmp);os.replace(tmp,out/'unified_review.xlsx')
    finally:tmp.unlink(missing_ok=True)
    summary={'finished':finished,'signature':sig,'policy_version':policy,'paths':sum(counts.values()),
             'unique_assets':len(unique),'active_unique_assets':len(active_unique),'content_counts':dict(counts),
             'visual_stage_counts':dict(stage_counts),'reporting_groups':{k:dict(v) for k,v in group_counts.items()},'playback_eligible':counts['GREEN_REVIEWED']}
    audit_fields=['id','asset_id','policy_version','decision','reviewer','scope','reason','reviewed_ns']
    with atomic_text(out/'review_audit.csv','utf-8-sig') as af:
        aw=csv.DictWriter(af,fieldnames=audit_fields);aw.writeheader()
        for r in c.execute('SELECT * FROM reviews ORDER BY id'):
            aw.writerow({k:safe_cell(r[k]) for k in audit_fields})
    write(out/'summary.json',summary)
    return summary

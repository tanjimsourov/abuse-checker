"""One live, path-free CSV for every MP4 beneath the selected source folder."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import ntpath
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import time
from urllib.error import HTTPError
import uuid

from download_reports import Client, file_hash
from export_catalog_abuse import duration_text
from run_live_abuse import SHA, process_snapshot, write_live_csv
from run_uploaded_batches import local_lock, route, signature, stage, write_plan


def workbook_tags(workbook):
    from openpyxl import load_workbook
    book = load_workbook(workbook, read_only=True)
    try:
        rows = iter(book['WithTag'].values)
        headers = [str(v).strip().lower() for v in next(rows)]
        keys = ('filename','title','artist','time')
        if any(headers.count(k)!=1 for k in keys):
            raise ValueError('Expected unique filename,title,artist,time fields in WithTag.')
        cols = [headers.index(k) for k in keys]
        tags = defaultdict(list)
        for row in rows:
            filename,title,artist,duration = (row[i] for i in cols)
            if isinstance(filename,str) and filename == ntpath.basename(filename):
                try:
                    dur = duration_text(duration)
                except ValueError:
                    dur = ''
                tags[ntpath.normcase(filename)].append([str(title or ''),str(artist or ''),dur])
        return {k:r[0] for k,r in tags.items() if len(r)==1}
    finally:
        book.close()


def media_metadata(file, ffprobe, preferred):
    title,artist,duration = preferred or ('','','')
    if ffprobe and not all((title,artist,duration)):
        try:
            completed = subprocess.run([ffprobe,'-v','error','-show_entries',
                 'format=duration:format_tags=title,artist,album_artist','-of','json',str(file)],
                 check=True,capture_output=True,text=True,encoding='utf-8',timeout=25)
            report = json.loads(completed.stdout).get('format',{})
            tags = {k.lower():v for k,v in report.get('tags',{}).items()}
            title = title or tags.get('title','')
            artist = artist or tags.get('artist','') or tags.get('album_artist','')
            if not duration:
                seconds = float(report.get('duration','nan'))
                if math.isfinite(seconds) and seconds > 0:
                    sec = round(seconds)
                    duration = f'{sec//3600:02d}:{sec//60%60:02d}:{sec%60:02d}'
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
    return [title or file.stem,artist or '',duration or '']


def make_plan(state, source, client, chunk_size, workbook=None, *, refresh=False):
    owner = {'source':str(source),'api':client.base,'size':chunk_size,
             'workbook':file_hash(workbook) if workbook else None}
    if state.exists() and not refresh:
        plan = json.loads(state.read_text(encoding='utf-8'))
        if plan['identity'] != owner:
            raise ValueError('Use the original folder/workbook/API or start a new output directory.')
        return plan
    if refresh:
        if not state.is_file():
            raise ValueError('No previous folder run exists to refresh in this output directory.')
        prior = json.loads(state.read_text(encoding='utf-8'))
        if prior['identity']['source'] != owner['source'] or len(prior['done'])!=len(prior['batches']):
            raise ValueError('Refresh requires a finished run for the same source root; otherwise resume it.')
    elif (state.parent/'abuse_status.csv').exists() or (state.parent/'abuse_status.csv').is_symlink():
        raise FileExistsError('Choose a new output directory; it already contains abuse_status.csv.')
    def raise_walk_error(error):
        raise error
    files = []
    for root, dirs, names in os.walk(source, onerror=raise_walk_error, followlinks=False):
        root = Path(root)
        def normal_dir(name):
            entry = root/name
            attrs = getattr(entry.lstat(), 'st_file_attributes', 0)
            return not entry.is_symlink() and not attrs & getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400)
        dirs[:] = [name for name in dirs if normal_dir(name)]
        for name in names:
            p = root/name
            if p.suffix.lower() != '.mp4':
                continue
            info = p.lstat()
            if stat.S_ISREG(info.st_mode) and p.resolve().is_relative_to(source):
                files.append({'path':p.relative_to(source).as_posix(),
                              'bytes':info.st_size,'mtime_ns':info.st_mtime_ns,'metadata':None})
    files.sort(key=lambda row:row['path'])
    if not files:
        raise ValueError('No MP4 files found under the source folder.')
    tags = workbook_tags(workbook) if workbook else {}
    if workbook and file_hash(workbook) != owner['workbook']:
        raise ValueError('Optional tag workbook changed during preflight.')
    names = Counter(ntpath.normcase(Path(row['path']).name) for row in files)
    for row in files:
        key = ntpath.normcase(Path(row['path']).name)
        row['tags'] = tags.get(key) if names[key]==1 else None
    plan = {'identity':owner,'batches':[{'id':uuid.uuid4().hex,'files':files[i:i+chunk_size]}
             for i in range(0,len(files),chunk_size)],'done':[],'rows':{},'scanner_signature':None}
    write_plan(state,plan)
    return plan


def prepare(client, source, output, batch, ffprobe):
    checkpoint = output/('.selection-'+batch['id']+'.json')
    if checkpoint.exists():
        selected = json.loads(checkpoint.read_text(encoding='utf-8'))
        for item in batch['files']:
            path = source/item['path']
            if (path.is_symlink() or not path.resolve().is_relative_to(source)
                    or signature(path)!=(item['bytes'],item['mtime_ns'])):
                raise ValueError(f'Source changed since this run began: {path}')
        return selected
    digests, metadata, invalid = {},{},[]
    for item in batch['files']:
        rel = item['path']
        path = source/rel
        expected = item['bytes'],item['mtime_ns']
        if path.is_symlink() or not path.resolve().is_relative_to(source) or signature(path)!=expected:
            raise ValueError(f'Source changed since inventory: {path}')
        metadata[rel] = media_metadata(path,ffprobe,item['tags'])
        if expected[0] > 0:
            digests[rel] = file_hash(path)
        else:
            invalid.append(rel)
        if signature(path)!=expected:
            raise ValueError(f'Source changed while preparing: {path}')
    hashes = list(dict.fromkeys(digests.values()))
    response = client.cache(hashes) if hashes else {'signature':None,'hits':{}}
    sig,hits = response['signature'],response['hits']
    if (not isinstance(hits,dict) or (sig is not None and (not isinstance(sig,str) or not SHA.fullmatch(sig)))
            or (hits and sig is None) or any(k not in hashes or type(v) is not int or v not in (0,1) for k,v in hits.items())):
        raise ValueError('The server returned an invalid cache lookup result.')
    first = {}
    for rel,digest in digests.items():
        if digest not in hits:
            first.setdefault(digest,rel)
    selected = {'signature':sig,'hits':hits,'digests':digests,'invalid':invalid,
                'metadata':metadata,'upload':list(first.values())}
    write_plan(checkpoint,selected)
    return selected


def selected_stage(client, source, batch, selection):
    picked = selection.result()
    include = set(picked['upload'])
    upload = {'id':batch['id'],'files':[item for item in batch['files'] if item['path'] in include]}
    if upload['files']:
        stats = stage(client,source,upload,return_digests=True,known_digests=picked['digests'])
        return upload, stats['sha256']
    return upload, []


def commit(output, state, plan):
    write_plan(state,plan)
    write_live_csv(output,plan)


def run_folder(client, source, output, state, plan, ffprobe, *, interval=1, retry=False):
    write_live_csv(output,plan)
    pending = [b for b in plan['batches'] if b['id'] not in plan['done']]
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        def schedule(batch):
            selection = pool.submit(prepare,client,source,output,batch,ffprobe)
            return selection,pool.submit(selected_stage,client,source,batch,selection)
        selection, staged = schedule(pending[0])
        for n,batch in enumerate(pending):
            prepared = selection.result()
            sig,hits = prepared['signature'],prepared['hits']
            if hits and plan['scanner_signature'] not in (None,sig):
                raise ValueError('Active scan settings changed; use a fresh output folder.')
            if hits:
                # Revalidate active signature and cached flags on resume before publishing old selections.
                current = client.cache(list(hits))
                if current != {'signature':sig,'hits':hits}:
                    raise ValueError('Cached results changed; use a fresh output folder.')
                plan['scanner_signature'] = sig
            for item in batch['files']:
                item['metadata'] = prepared['metadata'][item['path']]
            reuse = {rel:hits[digest] for rel,digest in prepared['digests'].items() if digest in hits}
            reuse.update((rel,None) for rel in prepared['invalid'])
            plan['rows'].update(reuse)
            # Persist metadata before any per-file results are published.
            commit(output,state,plan)
            upload,expected = staged.result()
            if n+1<len(pending):
                selection,staged = schedule(pending[n+1])
            if upload['files']:
                base = route(batch['id'])
                client.info(base+'/start','PUT',{'retry':retry})
                representative = {prepared['digests'][i['path']]:i['path'] for i in upload['files']}
                deadline = time.monotonic()+7*24*60*60
                while time.monotonic()<deadline:
                    response = client.info(base+'/results')
                    changed,receipt = process_snapshot(plan,upload,expected,response)
                    if changed:
                        for rel,digest in prepared['digests'].items():
                            first = representative.get(digest)
                            if first in plan['rows']:
                                plan['rows'][rel] = plan['rows'][first]
                        commit(output,state,plan)
                        print(f'{len(plan["rows"])} rows saved',flush=True)
                    if receipt:
                        client.info(base+'/ack','PUT',{'live_sha256':receipt})
                        break
                    time.sleep(interval)
                else:
                    raise TimeoutError('Wait expired. Resume with the same output folder.')
            plan['done'].append(batch['id'])
            write_plan(state,plan)
            print(f'Folder group {n+1}: {len(reuse)-len(prepared["invalid"])} cached, '
                  f'{len(upload["files"])} unique submitted, {len(plan["rows"])} total rows.',flush=True)


class FolderClient(Client):
    def cache(self, digests):
        with self.call('/abuse/v1/batches/cache/lookup','POST',{'sha256':digests},timeout=240) as response:
            return json.loads(response.read(16384))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--api',required=True)
    p.add_argument('--ca-bundle',required=True,type=Path)
    p.add_argument('--source',required=True,type=Path,help='Top-level media folder; scanned recursively')
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--workbook',type=Path,help='Optional WithTag metadata, never limits folder coverage')
    p.add_argument('--ffprobe',default='ffprobe')
    p.add_argument('--batch-size',type=int,default=100)
    p.add_argument('--retry-failed',action='store_true')
    p.add_argument('--refresh',action='store_true',help='Inventory new/changed files after a finished run')
    a = p.parse_args(argv)
    token = os.environ.get('ABUSE_CHECKER_API_TOKEN','')
    if not re.fullmatch(r'[A-Za-z0-9._~+/=-]{32,256}',token) or not 1<=a.batch_size<=100:
        p.error('Set the private API token and use 1–100 files per group.')
    try:
        source,out = a.source.resolve(strict=True),a.output.resolve()
        if not source.is_dir() or out.is_relative_to(source):
            raise ValueError('Use a source directory and an output directory outside the media tree.')
        workbook = a.workbook.resolve(strict=True) if a.workbook else None
        ffprobe = shutil.which(a.ffprobe)
        if ffprobe is None:
            print('ffprobe not found. Missing artist/duration tags will stay blank.',file=sys.stderr)
        client = FolderClient(a.api,token,a.ca_bundle)
        health = client.health()
        if health.get('mode')!='upload' or health.get('result_cache') is not True:
            raise ValueError('Update and restart the GPU upload API with result-cache support.')
        out.mkdir(parents=True,exist_ok=True)
        with local_lock(out):
            state = out/'folder-plan.json'
            plan = make_plan(state,source,client,a.batch_size,workbook,refresh=a.refresh)
            run_folder(client,source,out,state,plan,ffprobe,retry=a.retry_failed)
            return 2 if any(v is None for v in plan['rows'].values()) else 0
    except HTTPError as exc:
        print(f'API HTTP {exc.code}; resume with the same output folder after fixing the error.',file=sys.stderr)
        exc.close()
        return 1
    except (OSError,ValueError,KeyError) as exc:
        print(f'Folder abuse scan: {exc}',file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Stopped waiting. Repeat the same command to resume.',file=sys.stderr)
        return 130


if __name__=='__main__':
    raise SystemExit(main())

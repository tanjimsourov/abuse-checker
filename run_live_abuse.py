"""Scan the videos in a WithTag workbook and update one caller CSV as songs finish."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import hmac
import json
import ntpath
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.error import HTTPError
import uuid

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from zipfile import BadZipFile
from download_reports import Client, file_hash
from export_catalog_abuse import FIELDS, WITH_TAG, duration_text
from merge_abuse_status import StatusIndex, merge_workbook
from run_uploaded_batches import local_lock, route, signature, stage, write_plan

SHA = re.compile(r'[0-9a-f]{64}')


def catalog_records(workbook, source):
    files = defaultdict(list)
    for file in source.rglob('*'):
        if (file.suffix.lower() == '.mp4' and file.is_file() and not file.is_symlink()
                and file.resolve().is_relative_to(source)):
            files[ntpath.normcase(file.name)].append(file)
    book = load_workbook(workbook, read_only=True)
    try:
        sheet = book['WithTag']
        if sheet.max_column != 14:
            raise ValueError('Use the original WithTag sheet with columns A:N.')
        rows = iter(sheet.values)
        headers = tuple(str(v).strip().lower() for v in next(rows))
        if headers != WITH_TAG:
            raise ValueError('Use the original Disney Hits WithTag header layout.')
        entries, used, keys = [], set(), set()
        for n, row in enumerate(rows, 2):
            if all(v is None or v == '' for v in row):
                continue
            title, artist, filename = row[0], row[2], row[6]
            if any(not isinstance(v, str) or not v.strip() for v in (title, artist, filename)):
                raise ValueError(f'WithTag row {n} needs a title, artist and filename.')
            if filename != ntpath.basename(filename) or not filename.lower().endswith('.mp4'):
                raise ValueError(f'WithTag row {n} needs a bare MP4 filename like the Disney template.')
            candidates = files[ntpath.normcase(filename)]
            if len(candidates) != 1:
                raise ValueError(f'WithTag row {n}: {len(candidates)} files match {filename!r}; need exactly one.')
            file = candidates[0]
            path = file.relative_to(source).as_posix()
            duration = duration_text(row[3])
            key = title.strip().casefold(), artist.strip().casefold(), duration
            if path in used or key in keys:
                raise ValueError(f'WithTag row {n}: duplicate video or name/artist/duration key.')
            used.add(path)
            keys.add(key)
            size, mtime = signature(file)
            if size < 1:
                raise ValueError(f'WithTag row {n}: empty MP4.')
            entries.append({'path':path,'bytes':size,'mtime_ns':mtime,
                            'metadata':[title,artist,duration]})
        if not entries:
            raise ValueError('The workbook has no songs.')
        return entries
    finally:
        book.close()


def live_plan(path, workbook, source, api, size):
    identity = {'workbook_sha256':file_hash(workbook),'source':str(source),'api':api,'size':size}
    if path.exists():
        plan = json.loads(path.read_text(encoding='utf-8'))
        if plan['identity'] != identity:
            raise ValueError('Resume with the same workbook bytes, source, API and batch size.')
        return plan
    if (path.parent/'abuse_status.csv').exists() or (path.parent/'abuse_status.csv').is_symlink():
        raise FileExistsError('Use a new output folder; there is already an abuse_status.csv.')
    entries = catalog_records(workbook,source)
    if file_hash(workbook) != identity['workbook_sha256']:
        raise ValueError('Workbook changed during preflight.')
    batches = [{'id':uuid.uuid4().hex,'files':entries[i:i+size]} for i in range(0,len(entries),size)]
    plan = {'identity':identity,'batches':batches,'done':[],'rows':{},'scanner_signature':None}
    write_plan(path,plan)
    return plan


def write_live_csv(output, plan):
    file = output/'abuse_status.csv'
    if file.is_symlink():
        raise ValueError('CSV output cannot be a symlink.')
    metadata = {item['path']:item['metadata'] for batch in plan['batches'] for item in batch['files']}
    fd, name = tempfile.mkstemp(dir=output,prefix='.abuse-live-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for path,value in plan['rows'].items():
                writer.writerow([*metadata[path],value])
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name,file)
        if os.name == 'posix':
            dfd = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
    finally:
        Path(name).unlink(missing_ok=True)


def process_snapshot(plan, batch, expected, response):
    rows = response.get('rows')
    status = response.get('status')
    if status not in {'queued','running','complete','incomplete'}:
        raise ValueError(f'GPU job ended as {status}; uploads were not acknowledged.')
    final = status in {'complete','incomplete'}
    if not isinstance(rows,list) or len(rows) > len(expected) or (final and len(rows)!=len(expected)):
        raise ValueError('Unexpected live result row count.')
    sig = response.get('signature')
    if rows and (not isinstance(sig,str) or not SHA.fullmatch(sig)):
        raise ValueError('Live results have no valid scanner signature.')
    if rows and plan['scanner_signature'] not in (None,sig):
        raise ValueError('Scanner settings changed during this run. Start in a fresh output folder.')
    seen = {}
    for row in rows:
        if not isinstance(row,dict) or set(row) != {'slot','sha256','abuse'}:
            raise ValueError('Unexpected live result record.')
        slot, digest, value = row['slot'],row['sha256'],row['abuse']
        if (type(slot) is not int or not 0<=slot<len(expected) or slot in seen
                or digest!=expected[slot] or
                (value is None and not final) or (value is not None and (type(value) is not int or value not in (0,1)))):
            raise ValueError('Live result cannot be verified against the upload.')
        seen[slot] = value
    receipt = None
    if final:
        digest = hashlib.sha256(json.dumps([sig,rows],sort_keys=True,separators=(',',':')).encode('utf-8')).hexdigest()
        receipt = response.get('live_sha256')
        if not isinstance(receipt,str) or not hmac.compare_digest(digest,receipt):
            raise ValueError('Final live results receipt does not match.')
    updates = {}
    for slot,value in seen.items():
        rel = batch['files'][slot]['path']
        if rel in plan['rows']:
            if plan['rows'][rel] != value:
                raise ValueError('A previous result differs from the current result; do not import this CSV.')
        else:
            updates[rel] = value
    if rows:
        plan['scanner_signature'] = sig
    plan['rows'].update(updates)
    return len(updates), receipt


def run_live(client, source, output, plan, path, *, interval=1, retry=False, max_batches=None):
    pending = [b for b in plan['batches'] if b['id'] not in plan['done']]
    if max_batches is not None:
        pending = pending[:max_batches]
    write_live_csv(output,plan)  # Also rebuilds any CSV interrupted between checkpoint and publication.
    if not pending:
        return
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(stage,client,source,pending[0],return_digests=True)
        for offset,batch in enumerate(pending):
            expected = future.result()['sha256']
            base = route(batch['id'])
            client.info(base+'/start','PUT',{'retry':retry})
            if offset+1 < len(pending):
                future = pool.submit(stage,client,source,pending[offset+1],return_digests=True)
            deadline = time.monotonic()+7*24*60*60
            while time.monotonic() < deadline:
                count,receipt = process_snapshot(plan,batch,expected,client.info(base+'/results'))
                if count:
                    write_plan(path,plan)
                    write_live_csv(output,plan)
                    print(f'{len(plan["rows"])} results saved to abuse_status.csv',flush=True)
                if receipt:
                    client.info(base+'/ack','PUT',{'live_sha256':receipt})
                    plan['done'].append(batch['id'])
                    write_plan(path,plan)
                    break
                time.sleep(interval)
            else:
                raise TimeoutError('Live wait timed out; rerun with the same output directory.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api',required=True)
    parser.add_argument('--ca-bundle',required=True,type=Path)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--workbook',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--excel-out',type=Path,help='Write final workbook with column O after all songs complete')
    parser.add_argument('--batch-size',type=int,default=100)
    parser.add_argument('--poll-seconds',type=float,default=1)
    parser.add_argument('--max-batches',type=int)
    parser.add_argument('--retry-failed',action='store_true')
    a = parser.parse_args(argv)
    token = os.environ.get('ABUSE_CHECKER_API_TOKEN','')
    if not re.fullmatch(r'[A-Za-z0-9._~+/=-]{32,256}',token):
        parser.error('Set ABUSE_CHECKER_API_TOKEN in the current environment.')
    if (not 1<=a.batch_size<=100 or not .5<=a.poll_seconds<=60 or
            a.max_batches is not None and a.max_batches<1):
        parser.error('Use 1–100 files per batch, .5–60 poll seconds, and a positive batch limit.')
    try:
        source, book = a.source.resolve(strict=True), a.workbook.resolve(strict=True)
        out = a.output.resolve()
        if not source.is_dir() or not book.is_file() or out.is_relative_to(source):
            raise ValueError('Use a source directory, a tagged workbook, and a report folder outside the source.')
        if a.excel_out and a.excel_out.resolve().is_relative_to(source):
            raise ValueError('Use an Excel output path outside the video source tree.')
        client = Client(a.api,token,a.ca_bundle)
        health = client.health()
        if health.get('mode')!='upload' or health.get('live_results') is not True:
            raise ValueError('Update and restart the GPU upload API with live-results support first.')
        out.mkdir(parents=True,exist_ok=True)
        with local_lock(out):
            path = out/'live-plan.json'
            plan = live_plan(path,book,source,client.base,a.batch_size)
            run_live(client,source,out,plan,path,interval=a.poll_seconds,retry=a.retry_failed,
                     max_batches=a.max_batches)
            if len(plan['done']) < len(plan['batches']):
                return 2
            if any(value is None for value in plan['rows'].values()):
                print('Some scans did not complete; blank statuses are not 0.',file=sys.stderr)
                return 2
            if a.excel_out:
                if file_hash(book) != plan['identity']['workbook_sha256']:
                    raise ValueError('The workbook changed during this run. Restore it before merging.')
                # Pass exact source identifiers through the existing conservative workbook join.
                index = StatusIndex()
                from merge_abuse_status import full_path_key
                import posixpath
                for rel,value in plan['rows'].items():
                    key = full_path_key(str(source/rel))
                    kind, normalized = key
                    base = ntpath.basename(normalized) if kind=='win' else posixpath.basename(normalized)
                    index.paths[key] = value
                    index.filenames[(kind,base)].append(key)
                _,written = merge_workbook(book,a.excel_out,index,require_all=True)
                if not written:
                    raise ValueError('CSV saved; Excel identities could not all be verified.')
            return 0
    except HTTPError as exc:
        print(f'API HTTP {exc.code}; rerun with the same output folder to resume.',file=sys.stderr)
        exc.close()
        return 1
    except (OSError,ValueError,KeyError,BadZipFile,InvalidFileException,StopIteration) as exc:
        print(f'Live abuse scan: {exc}',file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Stopped waiting. Resume with the same output directory.',file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())

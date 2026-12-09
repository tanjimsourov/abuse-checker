"""Upload MP4 batches, prefetch one batch, and save each report on this machine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib.error import HTTPError
import uuid
from zipfile import BadZipFile

from download_reports import Client, download_job, file_hash


@contextmanager
def local_lock(folder):
    file = folder/'.batch-client.lock'
    with file.open('a+b') as f:
        if os.fstat(f.fileno()).st_size == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield  # Closing the descriptor releases the lock, including on errors.


def write_plan(path,data):
    fd,name=tempfile.mkstemp(dir=path.parent,prefix='.batch-plan-')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(data,f); f.flush(); os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        Path(name).unlink(missing_ok=True)


def signature(path):
    st=path.stat()
    return st.st_size,st.st_mtime_ns


def open_plan(plan_path, source, api, batch_size):
    if plan_path.exists():
        plan=json.loads(plan_path.read_text(encoding='utf-8'))
        if Path(plan['source'])!=source or plan['api']!=api or plan['batch_size']!=batch_size:
            raise ValueError('Use the same source, API and batch size when resuming this output folder.')
        return plan
    files=[]
    for path in sorted(source.rglob('*'),key=lambda p:p.relative_to(source).as_posix()):
        if (path.suffix.lower()!='.mp4' or path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(source)):
            continue
        size,mtime=signature(path)
        if size<1:
            raise ValueError('Empty MP4; repair or move it out of the source first: '+str(path))
        files.append({'path':path.relative_to(source).as_posix(),'bytes':size,'mtime_ns':mtime})
    if not files:
        raise ValueError('No MP4 files found in the source tree.')
    batches=[{'id':uuid.uuid4().hex,'files':files[i:i+batch_size]}
             for i in range(0,len(files),batch_size)]
    plan={'source':str(source),'api':api,'batch_size':batch_size,'batches':batches,'completed':{}}
    write_plan(plan_path,plan)
    return plan


def route(job):
    return '/abuse/v1/batches/'+job


def stage(client,source,batch,*, return_digests=False, known_digests=None):
    start=time.monotonic()
    uploaded=0
    records=[];paths=[]
    for item in batch['files']:
        p=source/item['path']
        expected=(item['bytes'],item['mtime_ns'])
        if p.is_symlink() or not p.resolve().is_relative_to(source) or signature(p)!=expected:
            raise ValueError('Source changed since the batch plan: '+str(p))
        checksum=known_digests[item["path"]] if known_digests is not None else file_hash(p)
        if signature(p)!=expected:
            raise ValueError('Source changed while hashing: '+str(p))
        records.append({'path':item['path'],'bytes':item['bytes'],'sha256':checksum})
        paths.append(p)
    base=route(batch['id'])
    result=client.info(base,'PUT',{'files':records})
    for i in result['missing']:
        p=paths[i]; rec=records[i]; item=batch['files'][i]
        expected=(item['bytes'],item['mtime_ns'])
        if signature(p)!=expected:
            raise ValueError('Source changed before upload: '+str(p))
        client.upload(base+'/files/'+str(i),p,rec['bytes'])
        uploaded+=rec['bytes']
        if signature(p)!=expected:
            raise ValueError('Source changed during upload: '+str(p))
    stats = {'stage_seconds':round(time.monotonic()-start,3),'uploaded_bytes':uploaded}
    if return_digests:
        stats['sha256'] = [rec['sha256'] for rec in records]
    return stats


def write_abuse_status(source, batch, destination):
    """Join the verified upload report to exact caller paths, never GPU paths."""
    expected = [item['path'] for item in batch['files']]
    if len(expected) != len(set(expected)):
        raise ValueError('Batch plan contains duplicate source paths.')
    wanted = set(expected)
    report = json.loads((destination/'unified_review.json').read_text(encoding='utf-8'))
    if not isinstance(report, list):
        raise ValueError('Unexpected unified report format; GPU copies remain staged.')
    statuses = {}
    binary = {'ORANGE_REVIEW': 1, 'UNVERIFIED_NO_FLAG': 0}
    known = set(binary) | {'INCOMPLETE', 'RED_CONFIRMED', 'GREEN_REVIEWED'}
    for row in report:
        if not isinstance(row, dict):
            raise ValueError('Invalid unified report row; GPU copies remain staged.')
        path, status = row.get('source'), row.get('content_status')
        if (not isinstance(path, str) or path not in wanted or path in statuses
                or not isinstance(status, str) or status not in known):
            raise ValueError('Report contains a duplicate, unexpected path or status; GPU copies remain staged.')
        complete = (row.get('source_integrity') == 'matching_attributes'
                    and row.get('visual_status') == 'complete')
        statuses[path] = binary.get(status) if complete else None
    if statuses.keys() != wanted:
        raise ValueError('Report is missing one or more requested source paths; GPU copies remain staged.')

    result = destination/'abuse_status.csv'
    fd, name = tempfile.mkstemp(dir=destination, prefix='.abuse-status-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(('song_name', 'song_path', 'abuse'))
            for relative in expected:
                path = source/relative
                writer.writerow((path.stem, str(path), statuses[relative]))
            f.flush()
            os.fsync(f.fileno())
        if result.is_symlink() or (result.exists() and
                (not result.is_file() or file_hash(name) != file_hash(result))):
            raise FileExistsError('Existing abuse_status.csv differs; no file was overwritten.')
        if not result.exists():
            os.replace(name, result)
            if os.name == 'posix':
                dfd = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
    finally:
        Path(name).unlink(missing_ok=True)
    return result


def run_batches(client,source,output,plan,plan_path,max_batches=None,retry_failed=False,interval=5):
    pending=[(i,b) for i,b in enumerate(plan['batches'],1) if b['id'] not in plan['completed']]
    if max_batches is not None:
        pending=pending[:max_batches]
    if not pending:
        print('No batches left for this plan.',flush=True)
        return 2 if 'incomplete' in plan['completed'].values() else 0
    with ThreadPoolExecutor(max_workers=1) as uploader:
        future=uploader.submit(stage,client,source,pending[0][1])
        for n,(index,batch) in enumerate(pending):
            wait_start=time.monotonic()
            timing=future.result()
            timing['upload_wait_seconds']=round(time.monotonic()-wait_start,3)
            job=batch['id']; base=route(job)
            client.info(base+'/start','PUT',{'retry':retry_failed})
            print(f"Batch {index}/{len(plan['batches'])}: scanning {len(batch['files'])} MP4s ({job})",flush=True)
            if n+1<len(pending):
                future=uploader.submit(stage,client,source,pending[n+1][1])
            status,destination=download_job(client,job,output,interval=interval,verify_existing=True)
            timing['gpu_job_seconds']=status.get('scan_seconds')
            if not destination:
                raise ValueError(f"Batch {index} {status['status']}; no uploaded copies were deleted. Check the GPU job log.")
            receipt=status.get('report_sha256')
            if not isinstance(receipt,str) or not re.fullmatch(r'[0-9a-f]{64}',receipt):
                raise ValueError('Missing valid report receipt; GPU copies remain staged.')
            write_abuse_status(source,batch,destination)
            client.info(base+'/ack','PUT',{'report_sha256':receipt})
            plan['completed'][job]=status['status']
            plan.setdefault('timing',{})[job]=timing
            write_plan(plan_path,plan)
            print(f"Batch {index} {status['status']}: saved reports to {destination}; GPU copies released.",flush=True)
            print(f"Batch {index} timing: staged {timing['stage_seconds']:.1f}s, "
                  f"upload wait {timing['upload_wait_seconds']:.1f}s, GPU job {timing['gpu_job_seconds']}s.",flush=True)
    return 2 if 'incomplete' in plan['completed'].values() else 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--api',required=True)
    p.add_argument('--ca-bundle',required=True,type=Path)
    p.add_argument('--source',required=True,type=Path,help='Local source tree containing MP4s')
    p.add_argument('--output',default=Path('abuse-batch-reports'),type=Path)
    p.add_argument('--batch-size',default=100,type=int)
    p.add_argument('--max-batches',type=int,help='Limit this invocation for a pilot; rerun normally to continue')
    p.add_argument('--retry-failed',action='store_true',help='Explicitly retry a failed or interrupted GPU batch')
    a=p.parse_args()
    token=os.environ.get('ABUSE_CHECKER_API_TOKEN','')
    if not re.fullmatch(r'[A-Za-z0-9._~+/=-]{32,256}',token):
        p.error('Set ABUSE_CHECKER_API_TOKEN to the rotated API token.')
    if not 1<=a.batch_size<=100 or a.max_batches is not None and a.max_batches<1:
        p.error('Use a batch size of 1–100 and a positive pilot batch count.')
    try:
        source=a.source.resolve(strict=True);out=a.output.resolve()
        if not source.is_dir() or out.is_relative_to(source):
            raise ValueError('Use a source directory and a separate output directory outside it.')
        out.mkdir(parents=True,exist_ok=True)
        client=Client(a.api,token,a.ca_bundle)
        if client.health().get('mode')!='upload':
            raise ValueError('This server is not configured for --upload-mode.')
        with local_lock(out):
            path=out/'batch-plan.json'
            plan=open_plan(path,source,client.base,a.batch_size)
            return run_batches(client,source,out,plan,path,a.max_batches,a.retry_failed)
    except HTTPError as exc:
        try:
            info=json.loads(exc.read(2048)); detail=info.get('error','')
        except (ValueError,AttributeError):
            detail=''
        finally:
            exc.close()
        print(f'API HTTP {exc.code}: {detail} Rerun with the same output folder to resume.',file=sys.stderr)
        return 1
    except (BadZipFile,OSError,ValueError,KeyError) as exc:
        print(f'Batch runner: {exc}',file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Stopped waiting. Rerun with the same output folder to resume.',file=sys.stderr)
        return 130


if __name__=='__main__':
    raise SystemExit(main())

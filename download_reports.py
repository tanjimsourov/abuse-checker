"""Run a GPU abuse scan and save the reports on this calling machine."""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import sys
import tempfile
import time
from urllib import error, parse, request
import uuid
from zipfile import BadZipFile, ZipFile

FILES = frozenset(('unified_review.json','unified_review.csv','unified_review.xlsx','summary.json'))
JOB_ID = re.compile(r'[0-9a-f]{32}')
MAX_ARCHIVE = 2 * 1024**3


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self, base, token, ca=None, *, allow_loopback_http=False):
        base = base.rstrip('/')
        uri = parse.urlsplit(base)
        if (not uri.hostname or uri.username is not None or uri.password is not None
                or uri.path or uri.query or uri.fragment):
            raise ValueError('Use a base API URL without a path, query or credentials.')
        if uri.scheme == 'https':
            ctx = ssl.create_default_context(cafile=str(ca)) if ca else ssl.create_default_context()
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        elif allow_loopback_http and uri.scheme == 'http' and uri.hostname == '127.0.0.1':
            ctx = None
        else:
            raise ValueError('An HTTPS API URL is required.')
        self.base = base
        self.headers = {'Authorization':'Bearer '+token}
        # Do not send credentials through environment proxies or follow redirects.
        handlers = [request.ProxyHandler({}), NoRedirect()]
        if ctx:
            handlers.append(request.HTTPSHandler(context=ctx))
        self.opener = request.build_opener(*handlers)

    @staticmethod
    def job_path(job_id):
        if not JOB_ID.fullmatch(job_id):
            raise ValueError('Invalid job ID.')
        return '/abuse/v1/jobs/'+job_id

    def call(self, route, method='GET', data=None, *, timeout=40):
        headers = dict(self.headers)
        if data is not None:
            headers['Content-Type'] = 'application/json'
            data = json.dumps(data).encode('utf-8')
        return self.opener.open(request.Request(self.base+route,data=data,headers=headers,
                                                method=method), timeout=timeout)

    def info(self, route, method='GET', data=None):
        with self.call(route,method,data) as res:
            return json.loads(res.read(16384))

    def health(self):
        data = self.info('/health')
        if data.get('service') != 'abuse-checker' or data.get('status') != 'ready':
            raise ValueError('The existing HTTPS listener is not serving the new abuse-checker API.')
        return data

    def submit(self, job_id, limit):
        return self.info(self.job_path(job_id), 'PUT', {'limit_per_gpu':limit})

    def status(self, job_id):
        return self.info(self.job_path(job_id))

    def upload(self, route, path, length):
        headers = {**self.headers, 'Content-Type':'application/octet-stream',
                   'Content-Length':str(length)}
        with Path(path).open('rb') as f:
            req = request.Request(self.base+route,data=f,headers=headers,method='PUT')
            with self.opener.open(req,timeout=60) as response:
                return json.loads(response.read(16384))

    def fetch(self, job_id, output_root, *, digest=None, verify_existing=False):
        output_root = Path(output_root).resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        destination = output_root/job_id
        if destination.is_symlink() or (destination.exists() and
                (not verify_existing or not destination.is_dir())):
            raise FileExistsError('The report folder already exists: '+str(destination))
        with tempfile.TemporaryDirectory(prefix='.abuse-download-', dir=output_root) as area:
            area = Path(area)
            archive = area/'reports.zip'
            ready = area/'ready'
            ready.mkdir(mode=0o700)
            with self.call(self.job_path(job_id)+'/reports.zip') as res, archive.open('xb') as f:
                count = 0
                downloaded = hashlib.sha256()
                for chunk in iter(lambda:res.read(1024*1024),b''):
                    count += len(chunk)
                    if count > MAX_ARCHIVE:
                        raise ValueError('Report archive exceeds the 2 GiB safeguard.')
                    downloaded.update(chunk);f.write(chunk)
            if digest and not hmac.compare_digest(downloaded.hexdigest(),digest):
                raise ValueError('The report archive SHA-256 does not match the GPU receipt.')
            with ZipFile(archive) as z:
                info = z.infolist()
                if (len(info) != len(FILES) or {x.filename for x in info} != FILES
                        or sum(x.file_size for x in info)>MAX_ARCHIVE):
                    raise ValueError('Unexpected files or size in report archive.')
                for x in info:
                    with z.open(x) as src, (ready/x.filename).open('xb') as dst:
                        shutil.copyfileobj(src,dst)
                        dst.flush();os.fsync(dst.fileno())
            if destination.exists():
                if not verify_existing or any(not (destination/name).is_file()
                     or (destination/name).is_symlink()
                     or file_hash(ready/name)!=file_hash(destination/name) for name in FILES):
                    raise FileExistsError('Existing reports do not match; no files were overwritten.')
            else:
                ready.rename(destination)
                if os.name=='posix':
                    fd=os.open(output_root,os.O_RDONLY|os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
        return destination


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def download_job(client, job_id, output, *, interval=5, timeout=7*24*60*60,
                 verify_existing=False):
    deadline = time.monotonic() + timeout
    while True:
        status = client.status(job_id)
        state = status['status']
        if state in {'complete','incomplete'}:
            return status, client.fetch(job_id,output,digest=status.get('report_sha256'),
                                        verify_existing=verify_existing)
        if state in {'failed','interrupted'}:
            return status, None
        if state not in {'queued','running'}:
            raise ValueError('Unknown job status.')
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Wait ended; the server job can continue. Resume using --job-id.')
        time.sleep(min(interval,remaining))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--api', required=True, help='Existing HTTPS base URL')
    p.add_argument('--ca-bundle', type=Path, required=True, help='Existing CA PEM on this machine')
    p.add_argument('--output', type=Path, default=Path('abuse-reports'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--job-id', help='Resume waiting for or downloading an existing job')
    mode.add_argument('--limit-per-gpu', type=int, help='Pilot limit of 1–1000')
    mode.add_argument('--check', action='store_true', help='Only check authenticated HTTPS readiness')
    args = p.parse_args()
    token = os.environ.get('ABUSE_CHECKER_API_TOKEN','')
    if not re.fullmatch(r'[A-Za-z0-9._~+/=-]{32,256}',token):
        p.error('Set ABUSE_CHECKER_API_TOKEN to the new token; do not pass it on the command line.')
    if args.limit_per_gpu is not None and not 1 <= args.limit_per_gpu <= 1000:
        p.error('--limit-per-gpu must be 1–1000.')
    try:
        client = Client(args.api,token,args.ca_bundle)
        client.health()
        if args.check:
            print('Authenticated HTTPS check passed for abuse-checker.')
            return 0
        job = args.job_id or uuid.uuid4().hex
        client.job_path(job)
        print('Job ID:',job,flush=True)
        if not args.job_id:
            client.submit(job,args.limit_per_gpu)
        status,destination = download_job(client,job,args.output)
        if destination:
            print(f"Reports saved on this machine: {destination} ({status['status']})",flush=True)
        else:
            print(f"Job {status['status']}; check the private GPU job log. No reports copied.",file=sys.stderr)
        return {'complete':0,'incomplete':2,'interrupted':130}.get(status['status'],1)
    except error.HTTPError as exc:
        print(f'API returned HTTP {exc.code}. No report files were overwritten.',file=sys.stderr)
        exc.close()
        return 1
    except (BadZipFile, OSError, ValueError, KeyError) as exc:
        print(f'Report client: {exc}',file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Stopped waiting locally. Resume with --job-id if the scan was submitted.',file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main())

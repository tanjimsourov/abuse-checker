"""Private REST service for the scan-only abuse checker."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import ssl
import subprocess
import sys
import threading
import time
from zipfile import ZIP_DEFLATED, ZipFile

from check_content import ROOT, DEFAULT_CONFIG, config, sha, write
from batch_transfer import BATCH_ROUTE, BatchError, BatchStore
from run_checker import exclusive_run
from live_progress import final_snapshot, pending_rows
from result_cache import ActiveSignature, ResultCache

REPORT_FILES = ('unified_review.json', 'unified_review.csv', 'unified_review.xlsx', 'summary.json')
ACTIVE = {'queued', 'running'}
JOB = re.compile(r'/abuse/v1/jobs/([0-9a-f]{32})(/reports\.zip)?')
LIVE = re.compile(r'/abuse/v1/batches/([0-9a-f]{32})/results')
JOB_ID = re.compile(r'[0-9a-f]{32}')
MAX_BODY = 1024
MAX_MANIFEST = 512*1024


def report_stamp(path):
    try:
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
    except FileNotFoundError:
        return None


class Jobs:
    def __init__(self, root, reports, run, *, factory=None, live_files=None, result_cache=None):
        self.root, self.run = Path(root), run
        self.reports = None if factory else Path(reports)
        self.factory = factory
        self.live_files = live_files
        self.result_cache = result_cache
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        for path in self.root.iterdir():
            if not JOB_ID.fullmatch(path.name):
                continue
            job = self.get(path.name)
            if job and job['status'] in ACTIVE:
                self.save({**job, 'status':'interrupted', 'reports_available':False})

    def get(self, job_id):
        if not JOB_ID.fullmatch(job_id):
            return None
        try:
            return json.loads((self.root/job_id/'status.json').read_text(encoding='utf-8'))
        except FileNotFoundError:
            return None

    def save(self, job):
        write(self.root/job['job_id']/'status.json', job)

    def submit(self, job_id, limit, *, retry=False):
        with self.lock:
            old = self.get(job_id)
            if old:
                if old['limit_per_gpu'] != limit:
                    return 409, {'error':'This job ID already has different parameters.'}
                if not (retry and old['status'] in {'failed','interrupted'}):
                    return (202 if old['status'] in ACTIVE else 200), old
            if self.stop.is_set() or (self.thread and self.thread.is_alive()):
                return 409, {'error':'A scan is already active. Try again after it finishes.'}
            job = {'job_id':job_id,'status':'queued','limit_per_gpu':limit,'reports_available':False}
            (self.root/job_id).mkdir(mode=0o700, exist_ok=True)
            live_dir = self.root/job_id/'live'
            if self.live_files and live_dir.exists():
                shutil.rmtree(live_dir)
            self.save(job)
            self.thread = threading.Thread(target=self.work, args=(job,))
            self.thread.start()
            return 202, job

    def work(self, job):
        folder = self.root/job['job_id']
        job = {**job, 'status':'running'}
        self.save(job)
        code, receipt, scan_seconds = None, None, None
        status = 'failed'
        live = None
        temp = folder/'.reports.zip.tmp'
        try:
            reports, run = self.factory(job['job_id']) if self.factory else (self.reports,self.run)
            before = {n:report_stamp(reports/n) for n in REPORT_FILES}
            scan_start = time.monotonic()
            code = run(job['limit_per_gpu'], folder/'scan.log', self.stop)
            scan_seconds = round(time.monotonic()-scan_start, 3)
            after = {n:report_stamp(reports/n) for n in REPORT_FILES}
            if self.stop.is_set() or code == 130:
                status = 'interrupted'
            elif code in (0,2) and all(after[n] and after[n] != before[n] for n in REPORT_FILES):
                with ZipFile(temp, 'x', compression=ZIP_DEFLATED, compresslevel=3) as archive:
                    for n in REPORT_FILES:
                        archive.write(reports/n, n)
                receipt = sha(temp)
                os.replace(temp, folder/'reports.zip')
                if self.live_files:
                    snapshot = final_snapshot(reports, self.live_files(job['job_id']))
                    write(folder/'live-final.json', snapshot)
                    live = snapshot['live_sha256']
                status = 'complete' if code == 0 else 'incomplete'
                if self.result_cache and live:
                    try:
                        self.result_cache.record(snapshot)
                    except Exception as exc:
                        # Optional acceleration must not hide a valid report.
                        print(f'Cache write failed: {type(exc).__name__}',file=sys.stderr,flush=True)
        except Exception as exc:
            print(f"Report job {job['job_id']} failed: {type(exc).__name__}", file=sys.stderr, flush=True)
        finally:
            temp.unlink(missing_ok=True)
            self.save({**job, 'status':status, 'exit_code':code, 'report_sha256':receipt,
                      'scan_seconds':scan_seconds, **({'live_sha256':live} if live else {}),
                      'reports_available':status in {'complete','incomplete'}})

    def close(self):
        with self.lock:
            self.stop.set()
            worker = self.thread
        if worker:
            worker.join()


def build_server(port, token, jobs, bind='127.0.0.1', tls=None, batches=None):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(30)
            super().setup()

        def log_message(self, fmt, *args):
            pass  # The job log is private; don't log request headers or URLs.

        def json_response(self, status, payload):
            data = json.dumps(payload).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def authorized(self):
            values = self.headers.get_all('Authorization', [])
            expected = ('Bearer '+token).encode()
            if len(values) == 1 and hmac.compare_digest(values[0].encode(), expected):
                return True
            self.json_response(401, {'error':'Bearer authentication required.'})
            return False

        def content_length(self):
            lengths = self.headers.get_all('Content-Length', [])
            if len(lengths) != 1 or self.headers.get('Transfer-Encoding'):
                raise ValueError('Missing or invalid Content-Length.')
            return int(lengths[0])

        def read_json(self, limit):
            length = self.content_length()
            if not 1 <= length <= limit or self.headers.get_content_type() != 'application/json':
                raise ValueError('Expected bounded JSON.')
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload,dict):
                raise ValueError('Expected a JSON object.')
            return payload

        def batch_put(self, route):
            batch, action, slot = route.groups()
            if slot is not None:
                if self.headers.get_content_type() != 'application/octet-stream':
                    raise BatchError('Use application/octet-stream for the video.')
                return 200,batches.put(batch,int(slot),self.rfile,self.content_length())
            if action is None:
                payload = self.read_json(MAX_MANIFEST)
                if set(payload)!={'files'}:
                    raise BatchError('Expected a files manifest.')
                return 200,batches.declare(batch,payload['files'])
            payload = self.read_json(MAX_BODY)
            if action == 'ack':
                job = jobs.get(batch)
                if set(payload) == {'live_sha256'}:
                    digest = payload['live_sha256']
                    if (not jobs.live_files or not job or not isinstance(digest,str)
                            or not job.get('live_sha256') or not hmac.compare_digest(digest, job['live_sha256'])):
                        raise BatchError('Final live results receipt does not match.',409)
                    return 200,batches.release(batch,job['report_sha256'],job)
                if set(payload)!={'report_sha256'}:
                    raise BatchError('Expected report_sha256 or live_sha256.')
                return 200,batches.release(batch,payload['report_sha256'],job)
            retry = payload.get('retry',False)
            if set(payload)-{'retry'} or type(retry) is not bool:
                raise BatchError('Expected an optional retry boolean.')
            info = batches.info(batch)
            old = jobs.get(batch)
            if not info['ready'] and not (old and info['released']):
                raise BatchError('The batch still has missing uploads.',409)
            return jobs.submit(batch,None,retry=retry)

        def do_POST(self):
            if not self.authorized():
                return
            if self.path != '/abuse/v1/batches/cache/lookup' or not jobs.result_cache:
                return self.json_response(404,{'error':'Not found.'})
            try:
                payload = self.read_json(16384)
                if set(payload) != {'sha256'}:
                    raise ValueError('Expected sha256.')
                return self.json_response(200,jobs.result_cache.lookup(payload['sha256']))
            except (ValueError,UnicodeError):
                return self.json_response(400,{'error':'Expected at most 100 valid SHA-256 identifiers.'})

        def do_PUT(self):
            if not self.authorized():
                return
            route = BATCH_ROUTE.fullmatch(self.path)
            if route and batches:
                try:
                    return self.json_response(*self.batch_put(route))
                except BatchError as exc:
                    return self.json_response(exc.code,{'error':str(exc)})
                except (ValueError,UnicodeError):
                    return self.json_response(400,{'error':'Invalid request data.'})
                except OSError:
                    return self.json_response(507,{'error':'The server could not read or store the upload.'})
            route = JOB.fullmatch(self.path)
            if not route or route[2] or batches:
                return self.json_response(404, {'error':'Not found.'})
            try:
                payload = self.read_json(MAX_BODY)
                if set(payload)-{'limit_per_gpu'}:
                    raise ValueError()
                limit = payload.get('limit_per_gpu')
                if limit is not None and (type(limit) is not int or not 1 <= limit <= 1000):
                    raise ValueError()
            except (ValueError, UnicodeError):
                return self.json_response(400, {'error':'Expected JSON with optional limit_per_gpu (1–1000).'})
            return self.json_response(*jobs.submit(route[1], limit))

        def do_GET(self):
            if not self.authorized():
                return
            if self.path == '/health':
                return self.json_response(200, {'service':'abuse-checker','status':'ready',
                                               'mode':'upload' if batches else 'fixed-source',
                                               'live_results':bool(jobs.live_files), 'result_cache':bool(jobs.result_cache)})
            live_route = LIVE.fullmatch(self.path)
            if live_route and jobs.live_files:
                job_id = live_route[1]
                job = jobs.get(job_id)
                if not job:
                    return self.json_response(404, {'error':'Job not found.'})
                try:
                    if job.get('live_sha256') and job['status'] in {'complete','incomplete'}:
                        payload = json.loads((jobs.root/job_id/'live-final.json').read_text(encoding='utf-8'))
                    elif job['status'] == 'running':
                        signature, rows = pending_rows(jobs.root/job_id/'live', jobs.live_files(job_id))
                        payload = {'signature':signature,'rows':rows}
                    else:
                        payload = {'signature':None,'rows':[]}
                    return self.json_response(200, {'status':job['status'], **payload})
                except (OSError, ValueError):
                    return self.json_response(409, {'error':'Live result data could not be verified.'})
            route = JOB.fullmatch(self.path)
            job = jobs.get(route[1]) if route else None
            if not job:
                return self.json_response(404, {'error':'Job not found.'})
            if not route[2]:
                return self.json_response(200, job)
            if not job['reports_available']:
                return self.json_response(409, {'error':'No completed reports for this job.'})
            path = jobs.root/job['job_id']/'reports.zip'
            try:
                f = path.open('rb')
            except FileNotFoundError:
                return self.json_response(404, {'error':'Report archive not found.'})
            with f:
                self.send_response(200)
                self.send_header('Content-Type','application/zip')
                self.send_header('Content-Disposition','attachment; filename="abuse-reports.zip"')
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(os.fstat(f.fileno()).st_size))
                self.end_headers()
                shutil.copyfileobj(f, self.wfile)

    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            exc = sys.exception()
            if not isinstance(exc, (ssl.SSLError, ConnectionError, TimeoutError)):
                print(f'Report API connection failed: {type(exc).__name__}',
                      file=sys.stderr, flush=True)

    server = Server((bind,port), Handler)
    if tls:
        try:
            server.socket = tls.wrap_socket(server.socket, server_side=True,
                                            do_handshake_on_connect=False)
        except Exception:
            server.server_close()
            raise
    return server


def scan_runner(source, scan_config, gpus):
    def run(limit, log, stop):
        cmd = ['bash', str(ROOT/'run-native.sh'), '--source', str(source),
               '--config',str(scan_config),'--gpus',gpus]
        if limit:
            cmd += ['--limit-per-gpu',str(limit)]
        env = os.environ.copy()
        env.pop('ABUSE_CHECKER_API_TOKEN', None)
        with log.open('ab') as output:
            with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=output,
                                  stderr=subprocess.STDOUT, start_new_session=True) as proc:
                while proc.poll() is None and not stop.wait(.25):
                    pass
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        return proc.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                return proc.wait()
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source_mode = p.add_mutually_exclusive_group(required=True)
    source_mode.add_argument('--source', type=Path)
    source_mode.add_argument('--upload-mode', action='store_true')
    p.add_argument('--batch-gib', type=int, default=60)
    p.add_argument('--reserve-gib', type=int, default=10)
    p.add_argument('--state-dir', type=Path, default=ROOT/'api-state')
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--gpus', default='0')
    p.add_argument('--bind', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--cert', type=Path, help='Server certificate chain (never the client CA alone)')
    p.add_argument('--key', type=Path, help='Private key on the GPU server; not included in ZIP')
    a = p.parse_args()
    token = os.environ.get('ABUSE_CHECKER_API_TOKEN','')
    if not re.fullmatch(r'[A-Za-z0-9._~+/=-]{32,256}',token):
        p.error('Set ABUSE_CHECKER_API_TOKEN to a new random token (at least 32 characters).')
    if bool(a.cert) != bool(a.key) or (not a.cert and a.bind != '127.0.0.1'):
        p.error('Non-loopback HTTPS requires both --cert and --key.')
    if not 1 <= a.port <= 65535:
        p.error('Invalid port.')
    from gpu_dispatch import gpu_list, validate_config
    gpu_list(a.gpus)
    source = a.source.resolve(strict=True) if a.source else None
    state = a.state_dir.resolve()
    if source and (not source.is_dir() or source.is_relative_to(state) or state.is_relative_to(source)):
        p.error('Use a fixed source directory, with API state outside it.')
    if a.batch_gib < 1 or a.reserve_gib < 1:
        p.error('--batch-gib and --reserve-gib must be positive integers.')
    cfg = config(a.config)
    validate_config(cfg)
    work = state/'work'
    cfg['reports'] = str(work/'content-checker')
    tls = None
    if a.cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(a.cert, a.key)
    os.umask(0o077)
    with exclusive_run(state):
        if a.upload_mode:
            batches = BatchStore(state/'batches', a.batch_gib*1024**3, a.reserve_gib*1024**3)

            def factory(batch):
                folder=batches.folder(batch)
                reports=folder/'work'
                scan_config=folder/'scanner-config.json'
                write(scan_config,{**cfg,'reports':str(reports/'content-checker'),
                                   'report_relative_sources':True,
                                   'live_progress':str(state/'upload-jobs'/batch/'live')})
                return reports,scan_runner(batches.videos(batch),scan_config,a.gpus)

            cache = ResultCache(state/'result-cache.sqlite3', ActiveSignature(cfg))
            cache.restore(state/'upload-jobs')
            jobs = Jobs(state/'upload-jobs', None, None, factory=factory,
                        live_files=lambda batch: batches.meta(batch)['files'], result_cache=cache)
        else:
            batches = None
            scan_config = state/'scanner-config.json'
            write(scan_config, cfg)
            jobs = Jobs(state/'jobs', work, scan_runner(source,scan_config,a.gpus))
        with build_server(a.port, token, jobs, bind=a.bind, tls=tls, batches=batches) as server:
            print(f"Abuse checker API listening on {a.bind}:{a.port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                jobs.close()


def terminate(*_):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, terminate)
    main()

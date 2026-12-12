"""Experimental opt-in rolling upload API, based on upstream 2b1f4bc.
Keeps existing authenticated endpoints, receipt validation and report ownership.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import shutil
import signal
import sys
import threading

ROOT=Path(__file__).resolve().parents[1]
BASE={'tools/gpu_dispatch.py':'9ce88dd1c8b3c9538815e56eaa35f8ca328c657d',
      'tools/report_api.py':'06e304f06514a70442aa48229b0a03e82924728f',
      'tools/catalog.py':'982dc90e735076126cdffa91544e85b02c7c191b',
      'tools/check_content.py':'eddced06be7610b7a420d8299df32ca6f2bc5214',
      'tools/content_checker/visual.py':'94d910811a4ef70c402cffd320f04891f317919c',
      'tools/run_checker.py':'42970a1e9d842e12da4dd73d5043f33c1417968e',
      'tools/batch_transfer.py':'8d7cf881b6c2637ec77b2ad936ae93522b7dc0ab',
      'tools/live_progress.py':'7bcb8ce131ec52ca96ca3a157cb77c5dde9f1a29',
      'tools/result_cache.py':'0c4ab2dbf940b49336c2f0f41706febe0ea4e846',
      'tools/persistent_gpu.py':'00f76cd02fd4dd21a740a15c6bbdb1759930f959'}


def verify_base(root=ROOT):
    for name,expected in BASE.items():
        raw=(root/name).read_bytes()
        if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=expected:
            raise RuntimeError(f'{name} differs from reviewed GitHub version')


def profile_settings():
    window=int(os.getenv('ROLL_WINDOW','8'))
    if window != 8:
        raise ValueError('The song streaming client requires an eight-song window')
    return window


def make_jobs(api,window):
    class RollingJobs(api.Jobs):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.threads={}
        def submit(self,job_id,limit,*,retry=False):
            with self.lock:
                old=self.get(job_id)
                if old:
                    if old['limit_per_gpu']!=limit:
                        return 409,{'error':'This job ID already has different parameters.'}
                    if not (retry and old['status'] in {'failed','interrupted'}):
                        return (202 if old['status'] in api.ACTIVE else 200),old
                self.threads={k:v for k,v in self.threads.items() if v.is_alive()}
                if self.stop.is_set() or job_id in self.threads or len(self.threads)>=window:
                    return 409,{'error':'A scan is already active. Try again after it finishes.'}
                if limit is not None:
                    return 400,{'error':'Rolling upload mode does not support pilot limits.'}
                job={'job_id':job_id,'status':'queued','limit_per_gpu':limit,'reports_available':False}
                (self.root/job_id).mkdir(mode=0o700,exist_ok=True)
                live_dir=self.root/job_id/'live'
                if self.live_files and live_dir.exists(): shutil.rmtree(live_dir)
                self.save(job)
                thread=threading.Thread(target=self.work,args=(job,))
                self.threads[job_id]=thread
                thread.start()
                return 202,job
        def close(self):
            with self.lock:
                self.stop.set()
                threads=list(self.threads.values())
            for t in threads: t.join()
    return RollingJobs


def make_store(bt,window):
    class RollingStore(bt.BatchStore):
        def release(self,batch,receipt,job):
            result=super().release(batch,receipt,job)
            if result.get('released'):
                folder=self.folder(batch)
                work=folder/'work'
                if work.exists():
                    shutil.rmtree(work)
                (folder/'scanner-config.json').unlink(missing_ok=True)
            return result

        def declare(self,batch,files):
            # Pinned upstream validation, with a bounded staging window instead of two.
            if not isinstance(files,list) or not 1<=len(files)<=bt.MAX_BATCH_FILES:
                raise bt.BatchError('Declare between 1 and 100 MP4 files per batch.')
            names=set();total=0
            for item in files:
                if not isinstance(item,dict) or set(item)!={'path','bytes','sha256'}:
                    raise bt.BatchError('A file needs path, bytes and sha256.')
                path=bt.safe_path(item['path']).as_posix()
                if path in names or type(item['bytes']) is not int or item['bytes']<1:
                    raise bt.BatchError('Duplicate path or invalid size.')
                if not isinstance(item['sha256'],str) or not bt.DIGEST.fullmatch(item['sha256']):
                    raise bt.BatchError('Invalid SHA-256.')
                names.add(path);total+=item['bytes']
            if any(str(parent) in names for name in names for parent in bt.PurePosixPath(name).parents):
                raise bt.BatchError('An input path conflicts with a directory path.')
            if total>self.max_bytes: raise bt.BatchError('Batch exceeds the configured staging byte limit.',413)
            with self.lock:
                folder=self.folder(batch)
                if (folder/'manifest.json').is_file():
                    if files!=self.meta(batch)['files']:
                        raise bt.BatchError('This batch ID has a different inventory.',409)
                    return self.info(batch)
                active=sum(not self.meta(d.name)['released'] for d in self.root.iterdir()
                           if bt.ID.fullmatch(d.name) and (d/'manifest.json').is_file())
                if active>=window: raise bt.BatchError('Rolling staging window is full.',409)
                folder.mkdir(mode=0o700,exist_ok=True)
                self.videos(batch).mkdir(mode=0o700,exist_ok=True)
                bt.write(folder/'manifest.json',{'files':files,'released':False})
                return self.info(batch)
    return RollingStore


def main():
    verify_base()
    window=profile_settings()
    # Parse these existing API options only to establish the shared model lock.
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--upload-mode',action='store_true');p.add_argument('--source')
    p.add_argument('--config',type=Path,default=ROOT/'config/content-checker.json')
    p.add_argument('--state-dir',type=Path,default=ROOT/'api-state')
    p.add_argument('--gpus')
    a,_=p.parse_known_args()
    if not a.upload_mode or a.source: raise ValueError('Rolling server requires --upload-mode')
    os.environ.setdefault('HF_HOME',str(ROOT/'models/huggingface-cache'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
    os.environ['ABUSE_PREINSTALLED_PYTHON']=sys.executable
    print(f'[ROLL] window={window}; one persistent worker per GPU; inference settings unchanged',flush=True)
    if a.gpus is None: sys.argv += ['--gpus',os.getenv('GPU_DEVICES') or '0,1,2,3']
    import report_api as api
    import gpu_dispatch as dispatch
    import batch_transfer as bt
    from rolling_fleet import RollingFleet
    from run_checker import exclusive_run
    cfg=api.config(a.config)
    model_root=Path(cfg['visual']['violence']['model_dir']).parent.resolve()
    state=a.state_dir.resolve()
    if state==model_root or state.is_relative_to(model_root) or model_root.is_relative_to(state):
        raise ValueError('Rolling state and model root must be separate')
    fleet=RollingFleet(state/'rolling-gpu-logs')
    prepare_lock=threading.Lock()
    original_prepare=dispatch.prepare_models
    def prepare(c):
        with prepare_lock: return original_prepare(c)
    # Hold the shared model lock once for the whole API lifetime. Individual
    # batch masters still acquire their own report-directory locks.
    @contextmanager
    def batch_lock(path):
        if Path(path).resolve()==model_root: yield
        else:
            with exclusive_run(path): yield
    local=threading.local()
    def launch(a,cfg,sig,jobs,workers_dir,doctor=False,progress=None):
        return fleet.launch(a,cfg,sig,jobs,workers_dir,doctor=doctor,progress=progress,
                            stop=local.stop,log=local.log)
    def runner(source,scan_config,gpus):
        def run(limit,log_path,stop):
            with Path(log_path).open('a',encoding='utf-8',buffering=1) as stream:
                def emit(s):
                    print(s,file=stream,flush=True);print(s,flush=True)
                local.stop,local.log=stop,emit
                try:
                    if stop.is_set():return 130
                    code=dispatch.main(['--source',str(source),'--config',str(scan_config),'--gpus',gpus])
                    return 130 if stop.is_set() else code
                except Exception as exc:
                    emit(f'[ROLL ERROR] {type(exc).__name__}: {exc}');return 1
                finally:
                    del local.stop,local.log
        return run
    old_build=api.build_server
    def build(*args,**kwargs):
        server=old_build(*args,**kwargs)
        Parent=server.RequestHandlerClass
        class Handler(Parent):
            def json_response(self,status,payload):
                if status==200 and self.path=='/health' and payload.get('service')=='abuse-checker':
                    payload={**payload,'rolling_profile':'rolling-v4','rolling_window':window}
                return super().json_response(status,payload)
        server.RequestHandlerClass=Handler
        return server
    api.Jobs=make_jobs(api,window)
    # Leave room for an unfinished batch from the previous 40-song client plan.
    api.BatchStore=make_store(bt,window+2)
    api.scan_runner=runner
    api.build_server=build
    dispatch.exclusive_run=batch_lock
    dispatch.prepare_models=prepare
    dispatch.launch_workers=launch
    signal.signal(signal.SIGTERM,api.terminate)
    with exclusive_run(model_root):
        try: api.main()
        finally: fleet.close()

if __name__=='__main__':
    try: main()
    except (OSError,RuntimeError,ValueError) as exc:
        print(f'[ROLL ERROR] {exc}',file=sys.stderr,flush=True);raise SystemExit(1)

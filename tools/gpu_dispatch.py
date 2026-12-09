"""Run the standalone visual checker: one persistent CUDA worker per selected GPU.

The master owns inventory, policy, reviews and exports. Each worker commits its
own stage attempts to SQLite; interrupted runs merge those attempts on restart.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from catalog import (append_event, connect, event_schema, export, fingerprint,
                     import_reviews, init_master, integrity, inventory, latest, merge,
                     pending, set_setting)
from live_progress import publish_asset
from check_content import DEFAULT_CONFIG, ROOT, config, manifest, screen, write
from run_checker import exclusive_run, gpu_preflight, make_analyzer, prepare_models, source_files


def validate_config(cfg):
    for detector in ('nudenet','violence'):
        if not cfg['visual'][detector].get('enabled',True) or cfg['visual'][detector].get('device')!='cuda:0':
            raise ValueError(f'{detector} must be enabled on cuda:0')
    if cfg['visual']['violence'].get('backend')!='transformers_qwen' or set(cfg['visual']['violence'].get('prompts',()))!={'physical_fighting','graphic_injury_or_weapon_attack'}:
        raise ValueError('Both Qwen CUDA violence categories must be enabled')


def gpu_list(value):
    devices=[x.strip() for x in value.split(',')]
    if not devices or any(not x.isdigit() for x in devices):
        raise argparse.ArgumentTypeError('Use comma-separated GPU indices, e.g. 0,1')
    indices=[int(x) for x in devices]
    if len(indices)!=len(set(indices)):
        raise argparse.ArgumentTypeError('GPU indices must be unique')
    return indices


def gpu_visibility(devices, inherited):
    """Interpret indices within the GPUs already visible to the parent process."""
    if inherited is None:
        return [str(x) for x in devices]
    visible=[x.strip() for x in inherited.split(',') if x.strip()]
    if not visible or any(x=='-1' for x in visible) or max(devices)>=len(visible):
        raise ValueError('Requested GPU index is outside CUDA_VISIBLE_DEVICES')
    return [visible[x] for x in devices]


def select_source(job):
    for row in job['paths']:
        if integrity(row)!='matching_attributes':continue
        try:
            if fingerprint(row['path'])[0]==job['asset_id']:
                return Path(row['path'])
        except (OSError, ValueError):pass
    raise ValueError('No current source path has the expected SHA-256')


def worker(plan_path):
    data=json.loads(Path(plan_path).read_text(encoding='utf-8'))
    cfg=data['config'];gpu=data['gpu'];sig=data['signature'];threads=data['threads']
    gpu_preflight(cfg,threads)
    analyzer=make_analyzer(cfg)
    if data['doctor']:
        print(f'[GPU {gpu}] CUDA smoke tests passed',flush=True)
        return 0
    for i,job in enumerate(data['jobs'],1):
        aid=job['asset_id']
        print(f'[GPU {gpu}] {i}/{len(data["jobs"])} | group {job["reporting_group"]} | {job["paths"][0]["path"]}',flush=True)
        for n in range(job['visual_budget']):
            try:
                source=select_source(job)
                visual=screen(source,cfg,sig,analyzer)
                if visual.get('source_sha256')!=aid or visual.get('signature')!=sig:
                    raise ValueError('Source changed between inventory and scan')
                if visual.get('status') not in ('complete','partial','error'):
                    raise ValueError('Unexpected visual result')
                # Reviews are exclusively owned by the master, never by a cache file.
                for key in ('review','reviewer','review_note','reviewed_at'):
                    visual.pop(key,None)
            except Exception as exc:
                visual={'status':'error','review_status':'INCOMPLETE','error':str(exc),'source_sha256':aid}
            with connect(data['database']) as c:
                event_schema(c);append_event(c,aid,sig,'visual',visual['status'],visual,gpu)
            print(f'[GPU {gpu}] visual {visual["status"]} | {len(visual.get("findings",[]))} findings | attempt {n+1}',flush=True)
            if visual['status']!='error':break
        if cfg.get('live_progress'):
            publish_asset(cfg['live_progress'], aid, sig, visual)
    return 0


def stop_workers(children):
    for p in children:
        if p.poll() is None:
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    end=time.monotonic()+8
    for p in children:
        try:p.wait(timeout=max(0.1,end-time.monotonic()))
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()


def launch_workers(a,cfg,sig,jobs,workers_dir,doctor=False,progress=None):
    visible=gpu_visibility(a.gpus,os.environ.get('CUDA_VISIBLE_DEVICES'))
    children=[];plans=[];run=uuid.uuid4().hex
    try:
        for i,queue in enumerate(jobs):
            if not queue and not doctor:continue
            gpu=a.gpus[i]
            base=workers_dir/f'{run}-gpu-{gpu}'
            plan=base.with_suffix('.plan.json');plans.append(plan)
            data={'config':cfg,'gpu':gpu,'signature':sig,'threads':a.cpu_threads,'doctor':doctor,
                  'jobs':queue,'database':str(base.with_suffix('.sqlite3'))}
            write(plan,data)
            env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[i], 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                 'OMP_NUM_THREADS':str(a.cpu_threads),'MKL_NUM_THREADS':str(a.cpu_threads),'OPENBLAS_NUM_THREADS':str(a.cpu_threads),
                 'PYTHONUNBUFFERED':'1'}
            children.append(subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker-plan',str(plan)],
                                             env=env,start_new_session=True))
            print(f'[DISPATCH] GPU {gpu} | {len(queue)} unique media jobs',flush=True)
        last=0
        while any(p.poll() is None for p in children):
            time.sleep(1)
            if progress and time.monotonic()-last>=30:
                progress();last=time.monotonic()
        return all(p.returncode==0 for p in children)
    finally:
        stop_workers(children)
        for p in plans:p.unlink(missing_ok=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'inputs')
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--mode',choices=('scan','doctor','prepare'),default='scan')
    p.add_argument('--gpus',type=gpu_list,default=gpu_list(os.getenv('GPU_DEVICES','0')))
    p.add_argument('--cpu-threads',type=int,default=os.getenv('CPU_THREADS','2'))
    p.add_argument('--group-size',type=int,default=None)
    p.add_argument('--max-attempts',type=int,default=None)
    p.add_argument('--limit-per-gpu','--limit',dest='limit',type=int)
    p.add_argument('--quantization',choices=('none','nf4'),default=os.getenv('QWEN_QUANTIZATION') or None)
    p.add_argument('--batch-frames',type=int,choices=range(1,5),default=os.getenv('BATCH_FRAMES') or None)
    p.add_argument('--verify-hashes',action='store_true')
    p.add_argument('--retry-errors',action='store_true')
    p.add_argument('--scan-only',action='store_true',help='Inventory and export without running GPU models')
    p.add_argument('--merge-only',action='store_true',help='Refresh inventory and merge/export existing results')
    p.add_argument('--check',action='store_true',help='Load and smoke-test all selected GPU models')
    p.add_argument('--import-reviews',type=Path)
    p.add_argument('--worker-plan',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    if a.worker_plan:return worker(a.worker_plan)
    if not 1<=a.cpu_threads<=16 or (a.limit is not None and a.limit<1):p.error('Invalid CPU threads or pilot limit')
    cfg=config(a.config)
    if cfg.get('policy')!='review_all':p.error('The catalog requires policy=review_all')
    policy=cfg.get('policy_version','smc-family-1')
    if not isinstance(policy,str) or not policy.strip():p.error('policy_version must be nonempty')
    group_size=a.group_size if a.group_size is not None else int(cfg.get('reporting_group_size',1000))
    max_attempts=a.max_attempts if a.max_attempts is not None else int(cfg.get('max_attempts',2))
    if not 1<=group_size or not 1<=max_attempts<=10:p.error('Invalid reporting group size or max attempts')
    if a.quantization is not None:cfg['visual']['violence']['quantization']=a.quantization
    if a.batch_frames is not None:cfg['visual']['inference_batch_frames']=a.batch_frames
    validate_config(cfg)
    if a.check:a.mode='doctor'
    if sum(map(bool,(a.scan_only,a.merge_only,a.import_reviews)))>1:p.error('Choose one catalog-only action')
    if (a.scan_only or a.merge_only or a.import_reviews) and a.mode!='scan':p.error('Catalog actions require scan mode')
    out=Path(cfg['reports']).parent.resolve();workers_dir=out/'workers';workers_dir.mkdir(parents=True,exist_ok=True)
    model_root=Path(cfg['visual']['violence']['model_dir']).parent
    source=a.source.resolve()
    for path in (out,model_root.resolve()):
        if source.is_dir() and path.is_relative_to(source):p.error('Models and outputs must be outside the input tree')
    with exclusive_run(out):
        # Keep shared weights stable until all worker processes have exited.
        with exclusive_run(model_root):
            if a.mode in ('doctor','prepare'):
                prepare_models(cfg);m=manifest(cfg);write(out/'model_manifest.json',m)
                if a.mode=='prepare':return 0
                return 0 if launch_workers(a,cfg,m['signature'],[[] for _ in a.gpus],workers_dir,doctor=True) else 1
            db=out/'progress.sqlite3'
            def merge_all(c):merge(c,workers_dir.glob('*.sqlite3'))
            with connect(db) as c:
                init_master(c);merge_all(c)
                set_setting(c,'report_relative_sources',
                            'yes' if cfg.get('report_relative_sources') is True else 'no')
                files=source_files(source) if source.exists() else []
                inventory(c,source,files,group_size,a.verify_hashes)
                print(f'[INVENTORY] {len(files)} media paths',flush=True)
            catalog_only=a.scan_only or a.merge_only or a.import_reviews
            # Do not invalidate or reapprove on the basis of an old stored signature.
            # Without verified local model files, the catalog remains incomplete.
            sig=None
            if not files and not catalog_only:
                with connect(db) as c:export(c,out,None,policy,finished=False)
                print('[ERROR] No supported videos found. Check INPUT_DIR.',file=sys.stderr,flush=True)
                return 2
            if not catalog_only:
                try:prepare_models(cfg)
                except Exception:
                    with connect(db) as c:export(c,out,None,policy,finished=False)
                    raise
            try:
                m=manifest(cfg);sig=m['signature'];write(out/'model_manifest.json',m)
            except FileNotFoundError:
                if not catalog_only:
                    with connect(db) as c:export(c,out,None,policy,finished=False)
                    raise
                print('[CATALOG] Model files not prepared; visual stage is pending.',flush=True)
            with connect(db) as c:
                set_setting(c,'signature',sig or '')
                if a.import_reviews:
                    try:
                        n=import_reviews(c,a.import_reviews,policy)
                    except Exception:
                        # No partial decisions are imported. Refresh the catalog so
                        # previously approved but changed paths are not left eligible.
                        export(c,out,sig,policy,finished=False)
                        raise
                    print(f'[REVIEW] Imported {n} decisions',flush=True)
                if catalog_only:
                    summary=export(c,out,sig,policy,finished=True)
                    print(json.dumps(summary),flush=True);return 0
                jobs=pending(c,sig,max_attempts,a.retry_errors,len(a.gpus),a.limit)
                if cfg.get('live_progress'):
                    # Recover committed complete results on retry without re-running them.
                    for aid, in c.execute('SELECT asset_id FROM assets'):
                        item = latest(c,aid,sig)
                        if item:
                            publish_asset(cfg['live_progress'], aid, sig, item['payload'])
                else:
                    export(c,out,sig,policy,finished=False)
            def progress():
                with connect(db) as c:
                    merge_all(c)
                    counts=dict(c.execute('SELECT status,count(*) FROM (SELECT status,row_number() OVER (PARTITION BY asset_id ORDER BY finished_ns DESC,event_id DESC) AS rn FROM events WHERE signature=? AND stage=\'visual\') WHERE rn=1 GROUP BY status',(sig,)))
                print(f'[CHECKPOINT] {counts}',flush=True)
            print(f'[DISPATCH] {sum(map(len,jobs))} unique pending assets; no total reporting-group limit',flush=True)
            ok=False
            try:
                ok=launch_workers(a,cfg,sig,jobs,workers_dir,progress=progress)
            finally:
                with connect(db) as c:
                    merge_all(c);summary=export(c,out,sig,policy,finished=ok)
                print('[CATALOG] '+json.dumps(summary),flush=True)
            if not ok:return 1
            # Review-required is a normal outcome, not a worker crash. Technical errors
            # (including a failed media scan) are visible and return nonzero.
            counts=summary['visual_stage_counts']
            return 2 if counts.get('error',0) or counts.get('partial',0) or (not a.limit and summary['content_counts'].get('INCOMPLETE',0)) else 0


def interrupted(signum,frame):
    raise KeyboardInterrupt


if __name__=='__main__':
    if '--worker-plan' not in sys.argv:
        signal.signal(signal.SIGTERM,interrupted)
    try:sys.exit(main())
    except KeyboardInterrupt:
        print('[INTERRUPTED] Committed worker attempts are preserved.',file=sys.stderr,flush=True);sys.exit(130)
    except Exception as exc:
        print(f'[ERROR] {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);sys.exit(1)

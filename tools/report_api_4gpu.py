"""Drop-in native API entrypoint with persistent, dynamically scheduled GPUs.

Uses the original report API, scanner, signature, review policy and wire format.
This adapter targets the reviewed upstream scanner; no original files are edited.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
# Git blob IDs for upstream orchestration interfaces this adapter depends on.
BASE = {'tools/gpu_dispatch.py':'9ce88dd1c8b3c9538815e56eaa35f8ca328c657d',
        'tools/report_api.py':'06e304f06514a70442aa48229b0a03e82924728f',
        'tools/catalog.py':'982dc90e735076126cdffa91544e85b02c7c191b'}


def verify_base(root=ROOT):
    for name, expected in BASE.items():
        raw = (root/name).read_bytes()
        actual = hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        if actual != expected:
            raise RuntimeError(f'{name} differs from the reviewed base; do not run this adapter over unreviewed changes.')


def pooled_runner(fleet, source, scan_config, gpus):
    def run(limit, log_path, stop):
        import gpu_dispatch as dispatch
        args = ['--source',str(source),'--config',str(scan_config),'--gpus',gpus]
        if limit:
            args += ['--limit-per-gpu',str(limit)]
        # Jobs allows only one active scan. The adapter replaces only the launch
        # hook in this API process; the original master logic runs unmodified.
        original = dispatch.launch_workers
        with Path(log_path).open('a', encoding='utf-8', buffering=1) as log:
            def emit(line):
                print(line, file=log, flush=True)
                print(line, flush=True)
            def launch(a,cfg,sig,jobs,workers_dir,doctor=False,progress=None):
                return fleet.launch(a,cfg,sig,jobs,workers_dir,doctor=doctor,
                                    progress=progress,stop=stop,log=emit,
                                    log_dir=Path(log_path).resolve().parents[2]/'gpu-pool-logs')
            dispatch.launch_workers = launch
            try:
                if stop.is_set():
                    return 130
                emit(f'[POOL] Scan starting | GPUs={gpus}')
                code = dispatch.main(args)
                emit(f'[POOL] Scanner exit={code}')
                return 130 if stop.is_set() else code
            except Exception as exc:
                emit(f'[POOL ERROR] {type(exc).__name__}: {exc}')
                fleet.close()
                return 1
            finally:
                dispatch.launch_workers = original
    return run


def main():
    verify_base()
    os.environ.setdefault('HF_HOME',str(ROOT/'models/huggingface-cache'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
    os.environ.setdefault('PYTHONUNBUFFERED','1')
    # Keep the server, cache manifest and scanner on the exact same interpreter.
    os.environ['ABUSE_PREINSTALLED_PYTHON'] = sys.executable
    if not any(x == '--gpus' or x.startswith('--gpus=') for x in sys.argv[1:]):
        sys.argv += ['--gpus', os.getenv('GPU_DEVICES') or '0,1,2,3']
    import report_api
    from persistent_gpu import PersistentGPUFleet
    fleet = PersistentGPUFleet()
    old_runner = report_api.scan_runner
    report_api.scan_runner = lambda source, cfg, gpus: pooled_runner(fleet, source, cfg, gpus)
    signal.signal(signal.SIGTERM, report_api.terminate)
    try:
        report_api.main()
    finally:
        fleet.close()
        report_api.scan_runner = old_runner


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr,flush=True)
        raise SystemExit(1)

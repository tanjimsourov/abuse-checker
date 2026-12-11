"""Work-conserving GPU scheduling for the pinned abuse-checker API.

The original dispatcher still owns inventory, policy, model signatures,
checkpoint merging and exports. Each isolated child calls its original worker
for one video at a time, with the same detector instance for the whole batch.
No model or detection settings are changed by this module.
"""
from __future__ import annotations

from collections import deque
from multiprocessing.connection import Connection, wait
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid


def _parent_watch(parent):
    # A killed API must not leave orphaned model processes holding GPU memory.
    while os.getppid() == parent:
        time.sleep(1)
    os.killpg(os.getpgrp(), signal.SIGTERM)


def worker_process(fd, parent):
    """Child only. Environment is pinned before importing any scanner code."""
    conn = Connection(fd)
    threading.Thread(target=_parent_watch, args=(parent,), daemon=True).start()
    import gpu_dispatch as dispatch
    analyzer = None
    original_preflight = dispatch.gpu_preflight
    original_factory = dispatch.make_analyzer
    batch = None
    plan = None
    try:
        while True:
            message = conn.recv()
            action = message['action']
            if action == 'stop':
                return 0
            if action == 'begin':
                batch = message['batch']
                plan = Path(message['plan'])
                reused = analyzer is not None
                if not reused:
                    original_preflight(batch['config'], batch['threads'])
                    analyzer = original_factory(batch['config'])
                else:
                    # Match the original per-batch adaptive inference lifetime.
                    if hasattr(analyzer, '_cuda_batch_caps'):
                        analyzer._cuda_batch_caps.clear()
                conn.send({'type':'ready', 'pid':os.getpid(), 'reused':reused})
            elif action == 'job':
                if batch is None or analyzer is None:
                    raise RuntimeError('Worker was not initialized')
                job = message['job']
                # Reuse the original complete scan/retry/checkpoint code. These
                # two bindings are changed only inside this private process.
                dispatch.write(plan, {**batch, 'doctor':False, 'jobs':[job]})
                dispatch.gpu_preflight = lambda *_: None
                dispatch.make_analyzer = lambda *_: analyzer
                try:
                    if dispatch.worker(plan) != 0:
                        raise RuntimeError('Original scanner worker failed')
                finally:
                    dispatch.gpu_preflight = original_preflight
                    dispatch.make_analyzer = original_factory
                    plan.unlink(missing_ok=True)
                conn.send({'type':'done', 'asset_id':job['asset_id']})
            else:
                raise ValueError('Invalid local pool command')
    except EOFError:
        return 0
    except Exception as exc:
        print(f'[POOL ERROR] {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
        try:
            conn.send({'type':'error', 'error':f'{type(exc).__name__}: {exc}'})
        except (OSError, EOFError):
            pass
        return 1
    finally:
        if plan is not None:
            plan.unlink(missing_ok=True)
        conn.close()


class GPUWorker:
    def __init__(self, gpu, visible, threads, log_dir, script):
        self.gpu = gpu
        self.log = log_dir / f'gpu-{gpu}.log'
        parent, child = socket.socketpair()
        env = dict(os.environ)
        env.pop('ABUSE_CHECKER_API_TOKEN', None)
        env.update(CUDA_VISIBLE_DEVICES=visible, HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS=str(threads),
                   MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                   PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
        try:
            with self.log.open('ab') as output:
                self.proc = subprocess.Popen(
                    [sys.executable, '-u', str(script), '--worker',
                     str(child.fileno()), str(os.getpid())],
                    env=env, stdin=subprocess.DEVNULL, stdout=output,
                    stderr=subprocess.STDOUT, pass_fds=(child.fileno(),),
                    start_new_session=True)
            self.conn = Connection(parent.detach())
        finally:
            parent.close()
            child.close()


class PersistentGPUFleet:
    """One child per selected GPU, each taking the next available video."""
    def __init__(self, script=None):
        self.script = Path(script or __file__).resolve()
        self.workers = []
        self.key = None

    def close(self):
        workers, self.workers = self.workers, []
        self.key = None
        for w in workers:
            try:
                w.conn.close()
            except OSError:
                pass
            if w.proc.poll() is None:
                try:
                    os.killpg(w.proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 8
        for w in workers:
            try:
                w.proc.wait(timeout=max(.1, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(w.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                w.proc.wait()

    def launch(self, a, cfg, sig, jobs, workers_dir, *, doctor=False,
               progress=None, stop=None, log=None, log_dir=None):
        from gpu_dispatch import gpu_visibility
        stop = stop or threading.Event()
        log = log or (lambda line: print(line, flush=True))
        # The original catalog filters duplicates, exhausted retries and completed
        # assets. Flatten its partitions: no work is stranded on a fixed GPU.
        pending = deque(sorted((job for q in jobs for job in q),
                               key=lambda j:(j['reporting_group'], j['asset_id'])))
        total = len(pending)
        if stop.is_set():
            return False
        if not pending and not doctor:
            log('[POOL] No pending assets; no GPU inference required.')
            return True
        workers_dir = Path(workers_dir)
        log_dir = Path(log_dir or workers_dir/'pool-logs')
        workers_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        visible = gpu_visibility(a.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
        key = (tuple(a.gpus), tuple(visible), a.cpu_threads, sig, str(log_dir.resolve()))
        run = uuid.uuid4().hex
        success = False
        try:
            if self.key != key or any(w.proc.poll() is not None for w in self.workers):
                self.close()
                for gpu, device in zip(a.gpus, visible):
                    self.workers.append(GPUWorker(gpu, device, a.cpu_threads, log_dir, self.script))
                self.key = key
            log(f'[POOL] {total} pending assets; {len(self.workers)} selected GPUs; dynamic shared queue')
            waiting = {}
            assigned = {w.gpu:0 for w in self.workers}
            completed = 0
            for w in self.workers:
                base = workers_dir/f'{run}-gpu-{w.gpu}'
                w.conn.send({'action':'begin', 'plan':str(base.with_suffix('.plan.json')),
                             'batch':{'config':cfg, 'signature':sig, 'gpu':w.gpu,
                                      'threads':a.cpu_threads, 'database':str(base.with_suffix('.sqlite3'))}})
                waiting[w.conn] = (w, None)
            last = time.monotonic()
            while waiting:
                if stop.is_set():
                    log('[POOL] Interrupted; committed checkpoints remain on disk.')
                    return False
                for w in self.workers:
                    if w.proc.poll() is not None:
                        raise RuntimeError(f'GPU {w.gpu} worker exited ({w.proc.returncode}); see {w.log}')
                for conn in wait(list(waiting), timeout=.25):
                    w, expected = waiting.pop(conn)
                    reply = conn.recv()
                    if reply['type'] == 'error':
                        raise RuntimeError(f'GPU {w.gpu}: {reply["error"]}; see {w.log}')
                    if expected is None:
                        if reply['type'] != 'ready':
                            raise RuntimeError('Invalid worker readiness response')
                        log(f'[POOL] GPU {w.gpu} ready | pid={reply["pid"]} | models={"reused" if reply["reused"] else "loaded"} | {w.log}')
                    else:
                        if reply['type'] != 'done' or reply['asset_id'] != expected:
                            raise RuntimeError('Invalid worker completion response')
                        completed += 1
                        log(f'[POOL] GPU {w.gpu} finished | {completed}/{total} | queued={len(pending)}')
                    # Retain the existing pilot per-worker cap if requested.
                    if not doctor and pending and (a.limit is None or assigned[w.gpu] < a.limit):
                        job = pending.popleft()
                        assigned[w.gpu] += 1
                        conn.send({'action':'job', 'job':job})
                        waiting[conn] = (w, job['asset_id'])
                if progress and time.monotonic()-last >= 30:
                    progress()
                    last = time.monotonic()
            if pending and not doctor:
                raise RuntimeError('Unassigned jobs remain; pilot capacity exceeded')
            if progress:
                progress()
            log(f'[POOL] Batch done: {completed}/{total}; GPU assignments={assigned}; models stay loaded')
            success = True
            return True
        except Exception as exc:
            log(f'[POOL ERROR] {type(exc).__name__}: {exc}')
            return False
        finally:
            if not success:
                self.close()
            for plan in workers_dir.glob(f'{run}-gpu-*.plan.json'):
                plan.unlink(missing_ok=True)


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != '--worker':
        raise SystemExit('Internal worker; start run-4gpu-api.sh instead.')
    raise SystemExit(worker_process(int(sys.argv[2]), int(sys.argv[3])))

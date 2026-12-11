"""Share persistent GPU workers across overlapping upload batches."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from multiprocessing.connection import wait
import os
from pathlib import Path
import threading
import time
import uuid
from persistent_gpu import GPUWorker, PersistentGPUFleet

@dataclass
class Group:
    remaining: int
    log: object
    done: threading.Event = field(default_factory=threading.Event)
    ok: bool = False

class RollingFleet:
    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.lock = threading.Lock()
        self.pending = deque()
        self.groups = {}
        self.halt = threading.Event()
        self.key = None
        self.thread = None
        self.error = None

    def close(self):
        self.halt.set()
        if self.thread:
            self.thread.join()

    def launch(self, a, cfg, sig, jobs, workers_dir, *, doctor=False,
               progress=None, stop=None, log=print):
        from gpu_dispatch import gpu_visibility
        if doctor or a.limit is not None:
            raise ValueError('Rolling API supports full upload scans only')
        flat = sorted((j for q in jobs for j in q),
                      key=lambda j: (j['reporting_group'], j['asset_id']))
        if not flat:
            return True
        if stop and stop.is_set():
            return False
        visible = gpu_visibility(a.gpus, os.environ.get('CUDA_VISIBLE_DEVICES'))
        key = (tuple(a.gpus), tuple(visible), a.cpu_threads, sig)
        gid = uuid.uuid4().hex
        group = Group(len(flat), log)
        Path(workers_dir).mkdir(parents=True, exist_ok=True)
        with self.lock:
            if self.halt.is_set() or self.error:
                log('[ROLL] Fleet unavailable: '+str(self.error))
                return False
            if self.key is not None and self.key != key:
                log('[ROLL] Scanner signature changed; restart API before scanning')
                return False
            self.groups[gid] = group
            for job in flat:
                task = uuid.uuid4().hex
                base = Path(workers_dir)/f'rolling-{task}'
                self.pending.append((gid, {
                    'task': task, 'plan': str(base.with_suffix('.plan.json')),
                    'batch': {'config': cfg, 'signature': sig, 'threads': a.cpu_threads,
                              'database': str(base.with_suffix('.sqlite3'))},
                    'job': job}))
            if self.thread is None:
                self.key = key
                self.thread = threading.Thread(target=self._loop, args=(a, visible),
                                               daemon=True)
                self.thread.start()
        log(f'[ROLL] {gid[:8]} submitted {len(flat)} videos to shared GPU queue')
        last = time.monotonic()
        while not group.done.wait(.25):
            if stop and stop.is_set():
                self.halt.set()
            if progress and time.monotonic()-last >= 30:
                progress()
                last = time.monotonic()
        return group.ok

    def _loop(self, a, visible):
        fleet = PersistentGPUFleet()
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            for gpu, device in zip(a.gpus, visible):
                fleet.workers.append(GPUWorker(gpu, device, a.cpu_threads,
                                               self.log_dir, fleet.script))
            states = {w.conn: ('idle', None, w) for w in fleet.workers}
            while not self.halt.is_set():
                for conn, (phase, task, w) in list(states.items()):
                    if w.proc.poll() is not None:
                        raise RuntimeError(f'GPU {w.gpu} exited; see {w.log}')
                    if phase != 'idle':
                        continue
                    with self.lock:
                        if not self.pending:
                            continue
                        gid, msg = self.pending.popleft()
                    conn.send({'action': 'begin', 'plan': msg['plan'],
                               'batch': {**msg['batch'], 'gpu': w.gpu}})
                    states[conn] = ('loading', (gid, msg), w)
                for conn in wait(list(states), timeout=.2):
                    phase, task, w = states[conn]
                    reply = conn.recv()
                    if reply['type'] == 'error':
                        raise RuntimeError(f'GPU {w.gpu}: {reply["error"]}; see {w.log}')
                    if phase == 'loading' and reply['type'] == 'ready':
                        gid, msg = task
                        conn.send({'action': 'job', 'job': msg['job']})
                        states[conn] = ('running', task, w)
                        print(f'[ROLL] GPU {w.gpu} ready | models={"reused" if reply["reused"] else "loaded"}',
                              flush=True)
                    elif phase == 'running' and reply['type'] == 'done':
                        gid, msg = task
                        if reply['asset_id'] != msg['job']['asset_id']:
                            raise RuntimeError('Worker completion mismatch')
                        states[conn] = ('idle', None, w)
                        with self.lock:
                            group = self.groups[gid]
                            group.remaining -= 1
                            remaining = group.remaining
                            group.log(f'[ROLL] GPU {w.gpu} finished video; batch remaining={remaining}')
                            if remaining == 0:
                                group.ok = True
                                del self.groups[gid]
                                group.done.set()
                    else:
                        raise RuntimeError(f'Unexpected GPU {w.gpu} response: {reply}')
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            print('[ROLL ERROR] '+self.error, flush=True)
        finally:
            fleet.close()
            self.halt.set()
            with self.lock:
                for group in self.groups.values():
                    group.done.set()
                self.groups.clear()
                self.pending.clear()

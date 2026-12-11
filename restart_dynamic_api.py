#!/usr/bin/env python3
"""Inspect or gracefully upgrade a directly launched abuse-checker API to the dynamic four-GPU pool.

Linux / Vast.ai only. Never changes scanner code, model weights, inference settings,
client plans, TLS, or API state. Existing credentials stay in process memory.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass

GPU_LIST = '0,1,2,3'
DISPATCH = re.compile(r'^\[DISPATCH\] GPU (\d+) \| (\d+) unique media jobs')


def option(args, name, default=None):
    """argparse's last-value semantics for ordinary string options."""
    value = default
    for i, item in enumerate(args):
        if item == name:
            if i + 1 == len(args) or args[i+1].startswith('--'):
                raise ValueError(f'Missing value after {name}')
            value = args[i+1]
        elif item.startswith(name + '='):
            value = item.split('=', 1)[1]
    return value


def replace_gpus(args):
    result = []
    i = 0
    while i < len(args):
        item = args[i]
        if item == '--gpus':
            if i + 1 >= len(args) or args[i+1].startswith('--'):
                raise ValueError('Missing --gpus value in old command')
            i += 2
        elif item.startswith('--gpus='):
            i += 1
        else:
            result.append(item)
            i += 1
    return result + ['--gpus', GPU_LIST]


def read_proc_strings(path):
    return [os.fsdecode(x) for x in path.read_bytes().split(b'\0') if x]


@dataclass
class API:
    pid: int
    argv: list[str]
    env: dict[str, str]
    cwd: Path
    repo: Path
    script_index: int

    @property
    def args(self):
        return self.argv[self.script_index+1:]

    @property
    def state(self):
        return (self.cwd / option(self.args, '--state-dir', str(self.repo/'api-state'))).resolve()

    @property
    def config(self):
        return (self.cwd / option(self.args, '--config', str(self.repo/'config/content-checker.json'))).resolve()

    def new_argv(self, scanner, rollback=False):
        script = 'report_api.py' if rollback else 'report_api_4gpu.py'
        return [scanner, '-u', str(self.repo/'tools'/script), *replace_gpus(self.args)]


def read_api(pid):
    proc = Path('/proc')/str(pid)
    argv = read_proc_strings(proc/'cmdline')
    cwd = Path(os.readlink(proc/'cwd'))
    env = dict(x.split('=', 1) for x in read_proc_strings(proc/'environ') if '=' in x)
    for i, arg in enumerate(argv[1:], 1):
        if arg.startswith('-') or Path(arg).name not in ('report_api.py', 'report_api_4gpu.py'):
            continue
        script = (cwd/arg).resolve()
        repo = script.parent.parent
        if script.parent.name != 'tools' or not script.is_file() or not (repo/'run-native.sh').is_file():
            continue
        if not any(x == '--upload-mode' or x == '--source' or x.startswith('--source=') for x in argv[i+1:]):
            raise ValueError('PID is not a recognized abuse-checker API command')
        if not env.get('ABUSE_CHECKER_API_TOKEN'):
            raise ValueError('API token was not present in the process startup environment; restart using your existing service launcher instead')
        return API(pid, argv, env, cwd, repo, i)
    raise ValueError('Use the API server PID (tools/report_api.py), not a gpu_dispatch.py worker PID')


def active_jobs(api):
    active = []
    for kind in ('jobs', 'upload-jobs'):
        for path in sorted((api.state/kind).glob('*/status.json')):
            try:
                job = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f'Cannot safely read job status: {path}') from exc
            if job.get('status') in {'queued', 'running'}:
                active.append((job.get('job_id', path.parent.name), job['status'], path.parent/'scan.log'))
    return active


def dispatch_entries(log):
    """Return recent dispatch counts without printing source names or secrets."""
    if not log.is_file():
        return []
    entries = []
    with log.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            match = DISPATCH.match(line)
            if match:
                entries.append(tuple(map(int, match.groups())))
    return entries[-8:]


def show(api, active):
    print(f'API PID: {api.pid}\nRepository: {api.repo}\nState: {api.state}\nConfig: {api.config}', flush=True)
    print(f"Current API --gpus: {option(api.args, '--gpus', '0 (default)')}")
    for key in ('CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'GPU_DEVICES', 'CPU_THREADS',
                'BATCH_FRAMES', 'QWEN_QUANTIZATION', 'ABUSE_PREINSTALLED_PYTHON', 'PYTHON_BIN'):
        print(f'{key}={api.env.get(key, "(unset)")}')
    print(f'Active jobs: {len(active)}')
    for job_id, status, log in active:
        print(f'  {job_id}: {status}; log: {log}')
        for gpu, count in dispatch_entries(log):
            print(f'    GPU {gpu}: {count} jobs dispatched (recent log history)')
    if option(api.args, '--gpus', '0') == GPU_LIST:
        print('API already requests four GPUs. The dynamic adapter removes fixed GPU queues and retains models between batches.')
    print('No API credentials are printed or written by this helper.', flush=True)


def python_for_scanner(api, env):
    explicit = env.get('ABUSE_PREINSTALLED_PYTHON')
    if explicit:
        return str(api.repo/explicit) if not Path(explicit).is_absolute() else explicit
    # Match the existing run-native.sh selection order without resolving a venv symlink.
    if not shutil.which('python3.11', path=env.get('PATH')) and Path('/venv/main/bin/python').is_file():
        return '/venv/main/bin/python'
    candidate = api.repo/'.venv-abuse/bin/python'
    return str(candidate) if candidate.is_file() else None


def verify_visibility(api, env):
    mask = env.get('CUDA_VISIBLE_DEVICES')
    if mask is not None:
        visible = [x.strip() for x in mask.split(',') if x.strip()]
        if len(visible) < 4 or '-1' in visible:
            raise RuntimeError('CUDA_VISIBLE_DEVICES currently exposes fewer than four GPUs. Inspect it first; use --unmask only if all four rented GPUs are assigned to this container.')
    py = python_for_scanner(api, env)
    if py:
        r = subprocess.run([py, '-c', 'import torch; print(torch.cuda.device_count())'],
                           env=env, cwd=api.repo, capture_output=True, text=True, timeout=60)
        try:
            count = int(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else -1
        except (ValueError, IndexError):
            count = -1
        if count < 4:
            raise RuntimeError(f'Scanner PyTorch GPU count check failed or saw fewer than four devices ({count}); no restart performed. Verify CUDA and the container GPU assignment.')
        print(f'PyTorch sees {count} GPUs.', flush=True)
    else:
        print('Scanner interpreter is not identifiable yet; the four-GPU smoke test must pass before starting the new API.', flush=True)


def stop_api(pidfd, timeout):
    # pidfd targets the exact inspected process; it cannot signal a reused PID.
    signal.pidfd_send_signal(pidfd, signal.SIGTERM)
    poll = select.poll()
    poll.register(pidfd, select.POLLIN)
    if not poll.poll(int(timeout*1000)):
        raise RuntimeError('API did not exit cleanly before timeout. No SIGKILL or replacement API was started; inspect the existing process and scan logs.')


def exec_api(api, argv, env):
    os.chdir(api.cwd)
    os.execvpe(argv[0], argv, env)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('pid', type=int, help='PID of the existing tools/report_api.py API process')
    p.add_argument('--restart', action='store_true', help='Explicitly stop the old API and launch a replacement in the foreground')
    p.add_argument('--rollback', action='store_true', help='Restart the original non-pooled API with four GPUs instead')
    p.add_argument('--interrupt-active', action='store_true', help='Allow graceful interruption of a running batch; resume with --retry-failed')
    p.add_argument('--unmask', action='store_true', help='Remove CUDA_VISIBLE_DEVICES for the replacement, if all four GPUs are assigned to this container')
    p.add_argument('--stop-timeout', type=int, default=120)
    a = p.parse_args()
    if a.pid <= 1 or a.stop_timeout <= 0:
        p.error('Invalid PID or stop timeout')
    if a.rollback and not a.restart:
        p.error('--rollback requires --restart')
    if a.interrupt_active and not a.restart:
        p.error('--interrupt-active requires --restart')
    if a.unmask and not a.restart:
        p.error('--unmask requires --restart')
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        p.error('Requires Linux pidfd support and Python 3.9+; otherwise restart using the existing service manager')
    fd = os.pidfd_open(a.pid)
    try:
        api = read_api(a.pid)
        active = active_jobs(api)
        show(api, active)
        if not a.restart:
            print('Inspection only. Nothing stopped or changed.')
            return 0
        if active and not a.interrupt_active:
            raise RuntimeError('Active job found. Pause the Windows client first; wait for the job to finish or explicitly add --interrupt-active.')
        new_env = dict(api.env)
        new_env['GPU_DEVICES'] = GPU_LIST
        if a.unmask:
            new_env.pop('CUDA_VISIBLE_DEVICES', None)
        scanner = python_for_scanner(api, new_env)
        if scanner is None:
            raise RuntimeError('Cannot identify the existing scanner Python. Use the service launcher with the correct interpreter instead.')
        if not a.rollback and not (api.repo/'tools/report_api_4gpu.py').is_file():
            raise RuntimeError('Install tools/report_api_4gpu.py and tools/persistent_gpu.py in the existing repo first.')
        new_env['ABUSE_PREINSTALLED_PYTHON'] = scanner
        if Path(scanner) == api.repo/'.venv-abuse/bin/python':
            libs = sorted((api.repo/'.venv-abuse/lib/python3.11/site-packages/nvidia').glob('*/lib'))
            if libs:
                new_env['LD_LIBRARY_PATH'] = ':'.join([*(str(x) for x in reversed(libs)), new_env.get('LD_LIBRARY_PATH','')]).rstrip(':')
        new_argv = api.new_argv(scanner, a.rollback)
        scanner_env = dict(new_env)
        scanner_env.pop('ABUSE_CHECKER_API_TOKEN', None)
        if not a.rollback:
            check = subprocess.run([scanner, '-c',
                "import sys; sys.path.insert(0,'tools'); import report_api_4gpu as a; a.verify_base(); import persistent_gpu"],
                cwd=api.repo, env=scanner_env, timeout=60)
            if check.returncode:
                raise RuntimeError('Dynamic adapter failed its base/import check; old API remains running.')
        verify_visibility(api, scanner_env)
        # Recheck after the visibility check, in case a client submitted a new job.
        if active_jobs(api) and not a.interrupt_active:
            raise RuntimeError('A scan became active. Pause the client and retry.')
        print('Stopping the current API gracefully. Existing database checkpoints and uploads are retained by the API.', flush=True)
        stop_api(fd, a.stop_timeout)
        print('Running four-GPU detector smoke tests with the same inference settings.', flush=True)
        try:
            result = subprocess.run(['bash', str(api.repo/'run-native.sh'), '--config', str(api.config),
                                     '--gpus', GPU_LIST, '--check'], cwd=api.repo, env=scanner_env)
            if result.returncode != 0:
                raise RuntimeError(f'GPU smoke check exit code {result.returncode}')
        except (OSError, RuntimeError, KeyboardInterrupt) as exc:
            print(f'Four-GPU smoke test did not pass: {exc}. Relaunching original API command and settings instead.', file=sys.stderr, flush=True)
            exec_api(api, api.argv, api.env)
        print('All selected GPU smoke tests passed. Launching the ' + ('original' if a.rollback else 'dynamic pooled') + ' four-GPU API in this terminal.', flush=True)
        exec_api(api, new_argv, new_env)
    finally:
        os.close(fd)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        sys.exit(1)

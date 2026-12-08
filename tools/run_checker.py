"""GPU-only model inference for standalone visual content screening."""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

from check_content import prepare, write
from content_checker.visual import VisualAnalyzer

EXTENSIONS = {'.mp4','.mkv','.mov','.avi','.webm','.m4v'}

@contextmanager
def exclusive_run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'.standalone-checker.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another checker is using this report directory') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def source_files(source):
    source = Path(source).resolve(strict=True)
    if source.is_file():
        if source.suffix.lower() not in EXTENSIONS:
            raise ValueError('Unsupported input extension: ' + source.suffix)
        return [source]
    if not source.is_dir():
        raise ValueError('Input must be a video or directory')
    return sorted({p.resolve() for p in source.rglob('*')
                   if p.is_file() and not p.is_symlink()
                   and p.suffix.lower() in EXTENSIONS and p.resolve().is_relative_to(source)})


def gpu_preflight(cfg, threads):
    import torch
    import onnxruntime as ort
    import cv2
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Expose a supported NVIDIA GPU; CPU AI fallback is disabled.')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Qwen requires BF16 CUDA support')
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('ONNX Runtime CUDA provider is missing')
    visual = cfg['visual']
    for name in ('nudenet','violence'):
        if not visual[name].get('enabled', True) or visual[name].get('device') != 'cuda:0':
            raise ValueError(f'{name} must be enabled on cuda:0 for this GPU-only package')
    if visual['violence'].get('backend') != 'transformers_qwen':
        raise ValueError('Use the CUDA Qwen backend')
    if set(visual['violence'].get('prompts',())) != {'physical_fighting','graphic_injury_or_weapon_attack'}:
        raise ValueError('Both violence categories must be enabled')
    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    with torch.cuda.device(0):
        value = (torch.ones((8,8), device='cuda:0') @ torch.ones((8,8), device='cuda:0')).sum().item()
        if value != 512:
            raise RuntimeError('CUDA arithmetic self-test failed')
        free, total = torch.cuda.mem_get_info(0)
    print(f'[GPU] {torch.cuda.get_device_name(0)} | free {free/2**30:.1f}/{total/2**30:.1f} GiB | torch={torch.__version__}', flush=True)
    print(f'[GPU] ORT providers: {ort.get_available_providers()}', flush=True)


def prepare_models(cfg):
    """Download only when the pinned model recipe has not completed locally."""
    nude = Path(cfg['visual']['nudenet']['model_path'])
    qwen = Path(cfg['visual']['violence']['model_dir'])
    revision = cfg['visual']['violence']['model_revision']
    if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision.lower()):
        raise ValueError('Qwen model_revision must be an immutable commit SHA')
    recipe = {'nudenet_revision':cfg['visual']['nudenet']['model_revision'],
              'qwen_revision':revision,'nudenet_path':str(nude),'qwen_path':str(qwen)}
    marker = qwen.parent/'.standalone-models-ready.json'
    try:
        stored = json.loads(marker.read_text())
        files = stored['files']
        ready = (stored['recipe'] == recipe and nude.is_file() and
                 bool(files) and all((qwen/name).is_file() and (qwen/name).stat().st_size == size
                                     for name,size in files.items()) and
                 any(name.endswith('.safetensors') for name in files))
    except (OSError,ValueError,KeyError,TypeError):
        ready = False
    if ready:
        print('[MODELS] Reusing locally prepared weights', flush=True)
        return
    print('[MODELS] Preparing pinned NudeNet and Qwen weights. First run requires internet and disk space.', flush=True)
    prepare(cfg)
    files = {str(p.relative_to(qwen)):p.stat().st_size for p in qwen.rglob('*')
             if p.is_file() and '.cache' not in p.relative_to(qwen).parts}
    if not files or not any(name.endswith('.safetensors') for name in files):
        raise RuntimeError('Qwen model weights missing after download')
    write(marker, {'recipe':recipe,'files':files})


def make_analyzer(cfg):
    import numpy as np
    import torch
    print('[MODELS] Loading detectors on CUDA; retaining them for the entire batch', flush=True)
    analyzer = VisualAnalyzer(cfg)
    # Actual detector calls (not merely import/provider checks). This tests runtime
    # operation on a synthetic image; it is not an accuracy validation.
    frame = np.zeros((320,320,3), dtype=np.uint8)
    for detector in analyzer.detectors:
        findings = detector.predict(frame)
        if not isinstance(findings, list):
            raise RuntimeError(f'{detector.name} smoke test returned invalid output')
        print(f'[GPU] {detector.name} inference smoke test completed', flush=True)
    torch.cuda.synchronize()
    return analyzer

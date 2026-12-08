"""Sampled visual content screening. No automatic safety certification."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'config/content-checker.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        temporary = f.name
    os.replace(temporary, path)


def config(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8-sig'))
    if cfg.get('policy') != 'review_all':
        raise ValueError('policy must be review_all')
    base = (path.parent / cfg.get('models_base', '.')).resolve()
    for group, key in [('nudenet', 'model_path'), ('violence', 'model_dir')]:
        cfg['visual'][group][key] = str((base / cfg['visual'][group][key]).resolve())
    cfg['reports'] = str((path.parent / cfg['reports']).resolve())
    return cfg


def manifest(cfg):
    """Exact local model digests, implementation and dependency provenance."""
    import importlib.metadata
    models = []
    for group, key in [('nudenet', 'model_path'), ('violence', 'model_dir')]:
        if not cfg['visual'][group].get('enabled', True):
            continue
        p = Path(cfg['visual'][group][key])
        if not p.exists():
            raise FileNotFoundError(f'Missing {group} model: {p}; run prepare first')
        files = [p] if p.is_file() else sorted(p.rglob('*'))
        files = [f for f in files if f.is_file() and '.cache' not in f.parts]
        if not files or (group == 'violence' and not any(f.suffix == '.safetensors' for f in files)):
            raise FileNotFoundError(f'Missing prepared model weights: {p}')
        models.append({'detector':group,'revision':cfg['visual'][group].get('model_revision'),
            'files':[{'path':str(f.relative_to(p) if p.is_dir() else f.name),'sha256':sha(f),'bytes':f.stat().st_size} for f in files]})
    versions={}
    for name in ('torch','torchvision','transformers','nudenet','onnxruntime-gpu','opencv-python-headless','numpy','bitsandbytes','accelerate','Pillow'):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]=None
    code={name:sha(ROOT/'tools'/name) for name in ('check_content.py','content_checker/visual.py','run_checker.py','catalog.py','gpu_dispatch.py') if (ROOT/'tools'/name).exists()}
    record={'visual_config':cfg['visual'],'ffprobe':cfg.get('ffprobe','ffprobe'),
            'models':models,'dependencies':versions,'implementation_sha256':code}
    record['signature']=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
    return record


def screen(source, cfg, signature, analyzer=None):
    source = Path(source).resolve()
    source_hash = sha(source)
    key = hashlib.sha256(json.dumps([str(source), source_hash, signature]).encode()).hexdigest()
    destination = Path(cfg['reports']) / (key + '.json')
    if destination.exists():
        try:
            report = json.loads(destination.read_text(encoding='utf-8'))
            if (isinstance(report, dict) and report.get('status') == 'complete'
                    and report.get('source') == str(source)
                    and report.get('source_sha256') == source_hash
                    and report.get('signature') == signature):
                print(f'[CACHED] {source.name}', flush=True)
                return report
        except (OSError, ValueError):
            print(f'[CACHE] Unreadable report; rescanning {source.name}', flush=True)
    try:
        result = subprocess.run([cfg.get('ffprobe', 'ffprobe'), '-v', 'error',
            '-show_streams', '-show_format', '-of', 'json', str(source)],
            capture_output=True, text=True, check=True, timeout=60)
        probe = json.loads(result.stdout)
        if not any(s.get('codec_type') == 'video' for s in probe['streams']):
            raise ValueError('No video stream; audio/lyric abuse screening is not implemented')
        duration = float(probe['format']['duration'])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid duration')
        if callable(analyzer):
            analyzer = analyzer()
        if analyzer is None:
            from content_checker.visual import VisualAnalyzer
            analyzer = VisualAnalyzer(cfg)
        print(f'[SCREEN] {source.name} ({duration:.1f}s)', flush=True)
        report = analyzer.analyse(source, duration)
        report['media_probe'] = probe
        if sha(source) != source_hash:
            raise ValueError('Source changed while screening')
    except Exception as exc:
        report = {'status': 'error', 'review_status': 'ORANGE_REVIEW', 'error': str(exc)}
    report.update(source=str(source), source_sha256=source_hash, signature=signature,
                  checked_at=datetime.now(timezone.utc).isoformat(), report_file=str(destination))
    write(destination, report)
    return report


def prepare(cfg):
    import importlib.util
    import shutil
    from huggingface_hub import snapshot_download
    nude = cfg['visual']['nudenet']; violence = cfg['visual']['violence']
    if nude.get('enabled', True):
        spec = importlib.util.find_spec('nudenet')
        if spec is None: raise RuntimeError('Install nudenet==3.4.2 first')
        target = Path(nude['model_path']); target.parent.mkdir(parents=True, exist_ok=True)
        bundled = Path(spec.origin).parent/'320n.onnx'
        if bundled.resolve() != target.resolve(): shutil.copy2(bundled, target)
    if violence.get('enabled', True):
        if violence.get('backend') != 'transformers_qwen':
            raise ValueError('The GPU checker requires the transformers_qwen backend')
        revision = violence.get('model_revision')
        if not revision or revision in ('main', 'unknown'):
            raise ValueError('Set an immutable model_revision before preparing models')
        snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct', revision=revision,
                          local_dir=violence['model_dir'])
    # The dispatcher writes the complete model manifest after preparation.

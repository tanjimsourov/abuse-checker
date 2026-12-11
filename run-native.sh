#!/usr/bin/env bash
# Standalone CUDA 12.6 environment (suitable for a CUDA 12.7-capable driver).
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
if [[ -z ${ABUSE_PREINSTALLED_PYTHON:-} ]] && ! command -v python3.11 >/dev/null && [[ -x /venv/main/bin/python ]]; then
  ABUSE_PREINSTALLED_PYTHON=/venv/main/bin/python
fi
if [[ -n ${ABUSE_PREINSTALLED_PYTHON:-} ]]; then
  [[ -x "$ABUSE_PREINSTALLED_PYTHON" ]] || { echo 'ABUSE_PREINSTALLED_PYTHON is not executable.' >&2; exit 1; }
  command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo 'FFmpeg and FFprobe are required.' >&2; exit 1; }
  export HF_HOME=${HF_HOME:-$ROOT/models/huggingface-cache}
  export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
  exec "$ABUSE_PREINSTALLED_PYTHON" -u tools/gpu_dispatch.py "$@"
fi
PYTHON_BIN=${PYTHON_BIN:-python3.11}
if [[ -x .venv-abuse/bin/python ]] && ! command -v "$PYTHON_BIN" >/dev/null; then
  PYTHON_BIN="$ROOT/.venv-abuse/bin/python"
fi
command -v "$PYTHON_BIN" >/dev/null || { echo 'Python 3.11 required; set PYTHON_BIN to its path.' >&2; exit 1; }
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo 'Install FFmpeg and FFprobe in this environment first.' >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA GPU driver not visible.' >&2; exit 1; }
# Prevent overlapping setup processes from modifying the same environment.
exec 9>"$ROOT/.abuse-install.lock"
flock -x 9
if [[ -f .venv-abuse/.installed && ! -f .venv-abuse/.installed-cu126-ort1201 ]]; then
  echo 'Older CUDA environment detected. Stop the checker, then move .venv-abuse aside and rerun.' >&2
  exit 1
fi
if [[ ! -x .venv-abuse/bin/python ]]; then "$PYTHON_BIN" -m venv .venv-abuse; fi
PY="$ROOT/.venv-abuse/bin/python"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,11)'
if [[ ! -f .venv-abuse/.installed-cu126-ort1201 ]]; then
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
  "$PY" -m pip install -r tools/requirements-content-checker.txt
  "$PY" -m pip install --no-deps nudenet==3.4.2
  "$PY" -c 'import torch,cv2,nudenet,transformers,onnxruntime as ort; assert torch.version.cuda == "12.6"; assert ort.__version__ == "1.20.1"; assert "CUDAExecutionProvider" in ort.get_available_providers()'
  touch .venv-abuse/.installed-cu126-ort1201
fi
flock -u 9
exec 9>&-
export GPU_DEVICES=${GPU_DEVICES:-0}
export HF_HOME=${HF_HOME:-$ROOT/models/huggingface-cache}
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export CPU_THREADS=${CPU_THREADS:-2}
export OMP_NUM_THREADS=$CPU_THREADS MKL_NUM_THREADS=$CPU_THREADS OPENBLAS_NUM_THREADS=$CPU_THREADS
for d in "$ROOT"/.venv-abuse/lib/python3.11/site-packages/nvidia/*/lib; do
  if [[ -d "$d" ]]; then LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; fi
done
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
exec "$PY" -u tools/gpu_dispatch.py "$@"

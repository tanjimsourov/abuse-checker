#!/usr/bin/env bash
# Standalone environment, separate from any existing karaoke environment.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
PYTHON_BIN=${PYTHON_BIN:-python3.11}
command -v "$PYTHON_BIN" >/dev/null || { echo 'Python 3.11 required; set PYTHON_BIN to its path.' >&2; exit 1; }
command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || { echo 'Install FFmpeg and FFprobe in this environment first.' >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo 'NVIDIA GPU driver not visible.' >&2; exit 1; }
if [[ ! -x .venv-abuse/bin/python ]]; then "$PYTHON_BIN" -m venv .venv-abuse; fi
PY=.venv-abuse/bin/python
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,11)'
if [[ ! -f .venv-abuse/.installed ]]; then
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
  "$PY" -m pip install -r tools/requirements-content-checker.txt
  "$PY" -m pip install --no-deps nudenet==3.4.2
  "$PY" -c 'import torch,cv2,nudenet,transformers,onnxruntime as ort; assert "CUDAExecutionProvider" in ort.get_available_providers()'
  touch .venv-abuse/.installed
fi
export GPU_DEVICES=${GPU_DEVICES:-0}
export HF_HOME=${HF_HOME:-$ROOT/models/huggingface-cache}
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2}
for d in "$ROOT"/.venv-abuse/lib/python3.11/site-packages/nvidia/*/lib; do
  if [[ -d "$d" ]]; then LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; fi
done
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
exec "$PY" -u tools/gpu_dispatch.py "$@"

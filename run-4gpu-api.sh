#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
export ABUSE_PREINSTALLED_PYTHON=${ABUSE_PREINSTALLED_PYTHON:-/venv/main/bin/python}
export GPU_DEVICES=${GPU_DEVICES:-0,1,2,3}
[[ -x "$ABUSE_PREINSTALLED_PYTHON" ]] || { echo 'Set ABUSE_PREINSTALLED_PYTHON to the existing scanner interpreter.' >&2; exit 1; }
if [[ ${1:-} == --check ]]; then
  shift
  exec bash run-native.sh --gpus "$GPU_DEVICES" --check "$@"
fi
if [[ ${1:-} == --monitor ]]; then
  exec nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv -l 2
fi
exec "$ABUSE_PREINSTALLED_PYTHON" -u tools/report_api_4gpu.py "$@"

#!/usr/bin/env bash
# Throughput starting point for one 24 GiB RTX 3090 / 12 logical CPU threads.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"
export CPU_THREADS=${CPU_THREADS:-8}
export BATCH_FRAMES=${BATCH_FRAMES:-4}
export QWEN_QUANTIZATION=${QWEN_QUANTIZATION:-none}
[[ "$CPU_THREADS" =~ ^([1-9]|1[0-2])$ ]] || { echo 'CPU_THREADS must be 1-12 for this instance profile.' >&2; exit 2; }
[[ "$BATCH_FRAMES" =~ ^[1-4]$ ]] || { echo 'BATCH_FRAMES must be 1-4.' >&2; exit 2; }
case "$QWEN_QUANTIZATION" in none|nf4) ;; *) echo 'QWEN_QUANTIZATION must be none or nf4.' >&2; exit 2;; esac
export OMP_NUM_THREADS=$CPU_THREADS MKL_NUM_THREADS=$CPU_THREADS OPENBLAS_NUM_THREADS=$CPU_THREADS
export TOKENIZERS_PARALLELISM=false
if [[ "${1:-}" = --monitor ]]; then
  exec nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv -l 2
fi
printf '[RTX 3090 profile] GPU 0 | CPU_THREADS=%s | BATCH_FRAMES=%s | QWEN_QUANTIZATION=%s\n' \
  "$CPU_THREADS" "$BATCH_FRAMES" "$QWEN_QUANTIZATION"
if [[ "${1:-}" = --check ]]; then
  shift
  exec bash "$ROOT/run-native.sh" --gpus 0 --check "$@"
fi
if [[ -z ${PYTHON_BIN:-} && -x "$ROOT/.venv-abuse/bin/python" ]]; then
  export PYTHON_BIN="$ROOT/.venv-abuse/bin/python"
fi
exec "${PYTHON_BIN:-python3.11}" "$ROOT/tools/report_api.py" --upload-mode --gpus 0 "$@"

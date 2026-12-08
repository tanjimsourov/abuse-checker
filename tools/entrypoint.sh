#!/bin/sh
set -eu
for d in /usr/local/lib/python3.11/site-packages/nvidia/*/lib; do
    if [ -d "$d" ]; then LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; fi
done
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
exec python -u /app/tools/gpu_dispatch.py "$@"

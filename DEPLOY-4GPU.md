# Dynamic four-GPU API upgrade (Vast.ai)

Target: the existing `/workspace/abuse-checker` GPU checkout on the 4 x RTX
5080 Vast instance. Reviewed upstream main: `ce02174a11ac219f326673e1b46c7d2cb8020b61`.

## What this changes

The original server statically assigns unique video hashes to fixed GPU queues,
and starts/loads four model processes for each batch. The new native API entry
point uses one work-conserving shared queue, one isolated CUDA subprocess per
selected GPU, and keeps the model instances loaded between API batches. A GPU
that finishes a video immediately receives the next pending asset. Different
video durations no longer strand pending videos on another GPU's queue.

The adapter invokes the existing dispatcher's inventory, deduplication, pending
selection, visual retry, SQLite checkpoint, review/export and live-result code.
It replaces the launch hook only in the new API process, and reuses the original
worker function inside each child with an already-loaded analyzer. Each batch
has new worker databases in its existing work directory. It resets the existing
per-batch adaptive CUDA batch caps at a new batch and recycles the entire fleet
if the model signature, device mapping or CPU-thread configuration changes.
If a child fails, it aborts the batch, closes the pool, and lets the original
retry/checkpoint flow recover committed work; it does not silently mark failed
work complete. A stopped API releases the GPU pool.

No original upstream files are changed. The upstream scanner's signature still
covers its original implementation and inference settings, not this new
orchestration adapter. The same scanner interpreter, model files, dependency
versions and inference settings should produce the existing scanner signature;
this is not a bypass of the client's signature verification. If it rejects a
signature, stop and investigate rather than resetting the signature by hand.
The adapter checks Git blob IDs of the three upstream modules it integrates
with and refuses an unreviewed source version.

Four GPUs cannot stay at 97% continuously when there are fewer than four pending
videos, the client has not finished uploading, video decode/hashing/export is
running, or a worker is waiting on a slow video. Models remain in VRAM across
batches but idle GPUs consume no inference compute. The existing API still
accepts one active batch; the client already prefetches the next batch. This
upgrade does not split one video across GPUs, stream individual partial uploads
into inference, or eliminate per-batch model-manifest hashing. No real RTX 5080
benchmark has been run. Inference settings are deliberately unchanged.

## Files

Copy these four new runtime files into the same paths in your GPU checkout:

- `tools/persistent_gpu.py`
- `tools/report_api_4gpu.py`
- `run-4gpu-api.sh`
- `restart_dynamic_api.py`

`tests/test_persistent_gpu.py` and `tests/test_restart_dynamic_api.py` are optional
CPU-only regression tests. This guide and `TEST-RESULTS.txt` are optional docs.
Do not upload the Windows client ZIP, token, CA, results, API state or model files
to the Git repository. Do not overwrite your existing `config/content-checker.json`,
`tools/gpu_dispatch.py`, `tools/catalog.py`, `tools/report_api.py` or client files.

## 1. Install into your existing repository

Recommended Git workflow: extract the ZIP into a local clone of the upstream
repository, preserving paths. Commit only the four new runtime files (plus the
optional tests/docs). Push/merge that addition into main using your usual Git
workflow. Then on Vast.ai:

```bash
cd /workspace/abuse-checker
git status --short
git pull --ff-only origin main
ls -l tools/persistent_gpu.py tools/report_api_4gpu.py restart_dynamic_api.py run-4gpu-api.sh
```

Do not pull unrelated scanner/dependency changes into an active resume workflow.
Alternatively upload this ZIP to Vast.ai (for example via Jupyter file upload),
extract to a temporary folder, and copy just the four new files into the paths
above. You do not need to clone/reinstall the repository or rent another instance.

## 2. Pause your Windows Docker client

Use Ctrl+C in its own terminal. Keep the complete `result/` folder and its
checkpoints, `.env`, and credentials. Prefer allowing the current GPU batch to
finish; do not manually acknowledge or delete staged media. Stop any manager
that would immediately restart the old API.

## 3. Inspect the running API

```bash
cd /workspace/abuse-checker
ps -ww -eo pid,ppid,etime,args | grep -E '[r]eport_api(_4gpu)?\.py|[g]pu_dispatch\.py|[p]ersistent_gpu\.py'
```

Use the API server PID, NOT a scanner worker or the PID from an old screenshot.
Replace `API_PID` below with the actual numeric value.

```bash
/venv/main/bin/python restart_dynamic_api.py API_PID
```

Inspection is read-only and never prints the API token. The helper needs Linux
pidfd support and access to the old process's startup environment. Confirm the
existing state directory, inference settings and interpreter. It will refuse a
restrictive visibility mask, an unreviewed base or an unidentified interpreter.

## 4. Restart the API (directly launched API only)

Use a persistent terminal such as tmux or your existing terminal setup. With the
client paused, use one of these commands. If the current job has finished:

```bash
/venv/main/bin/python restart_dynamic_api.py API_PID --restart
```

If you explicitly want to interrupt the active job and resume its checkpoints:

```bash
/venv/main/bin/python restart_dynamic_api.py API_PID --restart --interrupt-active
```

The helper preserves the original API arguments, cwd, environment/token, state
folder, port and TLS settings. It checks the adapter and GPU visibility before
stopping, gracefully stops the exact API PID, runs the original four-GPU CUDA
smoke test with the SAME inference settings, and starts `tools/report_api_4gpu.py`
in the foreground with `--gpus 0,1,2,3`. If the smoke check fails it attempts to
relaunch the original API with its original arguments and settings. It will not
force-kill a stuck old API. The new API itself is not a service supervisor.

If your API is managed by systemd/supervisord/a service manager, do NOT use the
restart helper. Update the existing service command instead. For a preinstalled
Vast runtime, use `/venv/main/bin/python -u tools/report_api_4gpu.py` instead of
`/venv/main/bin/python -u tools/report_api.py`, and explicitly specify
`--gpus 0,1,2,3`. Retain ALL other existing flags and environment values. Use the
same scanner Python that the existing native launcher uses. The helper can also
identify the native `.venv-abuse` interpreter and preserve its library paths.
Do not expose a new unencrypted public port. Reuse the same HTTPS endpoint.

## 5. Verify and resume

Confirm the original API health endpoint using your existing authenticated client.
On Windows, from the SAME existing client directory, run the command from its
START-HERE.md:

```powershell
docker compose --env-file .env run --rm --build abuse-client
```

The uploaded client's `docker_folder20.py` already includes `--retry-failed` and
40-file batches. Do not change the client endpoint, batch size, output folder or
start a fresh plan. The client should resume unfinished batches and retain
previous results. If you use a different manual client command, retain all its
options and add `--retry-failed` for an interrupted/failed batch.

On Vast.ai, in a second terminal:

```bash
watch -n 2 nvidia-smi
```

The first new scan should print (example, not real hardware output):

```
[POOL] 40 pending assets; 4 selected GPUs; dynamic shared queue
[POOL] GPU 0 ready | pid=... | models=loaded | ...
[POOL] GPU 1 ready | pid=... | models=loaded | ...
[POOL] GPU 2 ready | pid=... | models=loaded | ...
[POOL] GPU 3 ready | pid=... | models=loaded | ...
[POOL] GPU 2 finished | ... | queued=...
[POOL] Batch done: 40/40; GPU assignments={...}; models stay loaded
```

The next nonempty batch should show `models=reused` and the same worker PIDs.
The per-job `scan.log` includes scheduler events; individual GPU scan/decode,
model errors and inference progress are appended under
`<existing-state-dir>/gpu-pool-logs/gpu-0.log` through `gpu-3.log`. The original
master's inventory, checkpoint and export messages appear in the API console.
Review worker logs for CUDA OOM, runtime incompatibility, slow videos, or errors.
Compare throughput over several representative batches, not just a single GPU
utilization snapshot. These persistent logs can grow; retain/rotate them when
stopped. If fewer than four GPUs pass real CUDA smoke tests, do not force the
upgrade or change quantization mid-plan. Diagnose GPU memory/runtime first.

## 6. Roll back if necessary

Pause the client. Find the NEW `report_api_4gpu.py` API PID, then run:

```bash
/venv/main/bin/python restart_dynamic_api.py NEW_API_PID --restart --rollback
```

Add `--interrupt-active` only if you intend to interrupt an active batch.
This restores the original `report_api.py` entrypoint with four GPUs, using the
same flags, state and settings. Alternatively restore the old service command.
No deletion of model files, result databases, or uploaded media is needed.

## Validation

In the creation environment: 13 CPU-only regression tests passed. They exercised
real subprocesses and local IPC with simulated detectors, dynamic assignment
from a deliberately single-GPU static partition, model/process reuse over two
batches, pinned GPU visibility, failure recovery, interruption, pilot limits,
API hook restoration, restart configuration preservation and rollback.

Run just the added tests in the GPU checkout if desired:

```bash
PYTHONPATH=tools /venv/main/bin/python -m unittest discover -s tests -p test_persistent_gpu.py -v
PYTHONPATH=tools /venv/main/bin/python -m unittest discover -s tests -p test_restart_dynamic_api.py -v
```

The original upstream test suite and actual RTX 5080 inference were not run here.
The real four-GPU smoke check and a representative multi-batch pilot remain
mandatory. No sustained utilization percentage or detection accuracy claim has
been measured. The package was not pushed to GitHub or installed on Vast.ai.

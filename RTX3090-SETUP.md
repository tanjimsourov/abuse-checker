# RTX 3090 / six-CPU profile

This is a starting configuration for the pictured **single RTX 3090 with
24 GiB VRAM and six allocated CPU threads**, not a measured speed claim.
It preserves two-second screening, the denser flagged-window recheck, and
both detectors. Start with:

| Setting | Default |
| --- | --- |
| GPU | Logical CUDA GPU 0; one active scan worker |
| Qwen | Original BF16 weights, no automatic quantization |
| Frame inference group | 2 frames; compare 4 in a pilot |
| CPU threads | 4 scanner threads by default; use 2 if the machine is shared |
| Transfer | Up to 100 MP4s per batch, next batch uploaded during the current scan |

The CPU setting is a thread budget for the scan libraries, not a hard
host-wide usage limit. Do not run the old karaoke GPU workload alongside
the throughput pilot. If CUDA cannot fit a batched call, the worker retries
with a smaller inference group and remembers that cap while it is loaded.
It does not skip frames. If a frame cannot be processed even individually,
the report stays partial rather than treating it as checked.

## GPU instance

After extracting the ZIP, use the native launch wrapper. Keep the existing
HTTPS proxy or direct certificate and mapped port flags described in
[BATCH-SETUP.md](BATCH-SETUP.md) and [API-SETUP.md](API-SETUP.md).
Do not redefine or expose the caller's token; load the rotated token into
`ABUSE_CHECKER_API_TOKEN` using your existing secret setup.

```bash
cd /workspace/abuse-checker-rtx3090
bash run-rtx3090-api.sh --check
bash run-rtx3090-api.sh
```

The normal launcher defaults to upload mode on the private local listener.
If your current listener is direct HTTPS, pass your existing `--bind`,
internal `--port`, `--cert` and `--key` values to the second command.
Run the monitor in another GPU terminal while a pilot is scanning:

```bash
bash run-rtx3090-api.sh --monitor
```

## Tune using a controlled pilot

1. From the calling machine, run the batch client in [BATCH-SETUP.md](BATCH-SETUP.md)
   with a small, representative MP4 folder (short and long clips, varied
   resolutions and codecs). Use the same videos and output outside the
   source tree. Discard neither flagged findings nor technical errors.
2. After the baseline completes, use a **fresh caller output folder** and a
   separate GPU `--state-dir` so the next pilot really scans those videos
   instead of resuming completed work. Try
   `BATCH_FRAMES=4 bash run-rtx3090-api.sh ...` only with GPU memory headroom;
   keep the TLS flags the same. Test `CPU_THREADS=2` separately if CPU is
   already busy. Change one setting per comparison.
3. Compare elapsed scan and upload-wait times in the caller console and
   `batch-plan.json`; verify GPU peak memory, incomplete reports and
   `cuda_batch_caps` in individual visual evidence on the GPU. GPU-job
   time includes scanner startup and report export. Upload time includes
   local hashing and transfer. Choose the fastest run with comparable
   screening coverage and no memory failures.

First use includes the initial downloads, so do not compare a cold run
with a warmed cache. This version reuses model files on disk but reloads
the models for each batch. It overlaps uploads with scanning, not model
startup. Neither a 95% utilization target nor a time for 100 videos can be
guaranteed from the dashboard alone.

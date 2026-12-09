# GPU Abuse Checker — scan only

For the single RTX 3090 instance, start with [RTX3090-SETUP.md](RTX3090-SETUP.md).

This package screens videos for **possible nudity and visible violence**. It
writes reports, not videos. It never blurs, re-encodes, deletes or replaces
source media. It does not analyse audio or lyrics, classify music, run karaoke
jobs or publish to a live catalog.

## Run on the NVIDIA GPU machine

The checker needs a directory the instance can already read. Stage the inputs or
mount your existing library read-only. The ZIP does not contain an FTP client, credentials
or model weights. Keep the models and reports on writable
local storage, outside the input tree. Do not put the SQLite databases on a
network share.

### Native launch (for a Vast.ai container without Docker)

You need Python 3.11 with venv, FFmpeg/ffprobe, access to a BF16-capable NVIDIA
GPU, and internet access for the first dependency and model download. Budget at
least 40 GB for the runtime and weights, plus working space and any local media.
A 24 GiB GPU is a starting point, not a verified capacity guarantee.

From the extracted folder:

```bash
# Test real CUDA detector inference before scanning
bash run-native.sh --gpus 0 --check

# Pilot on a representative staged sample
bash run-native.sh --source /path/to/pilot-videos --gpus 0 --limit-per-gpu 25

# Full run: no total file limit. Use --gpus 0,1 on a two-GPU instance.
bash run-native.sh --source /path/to/video-library --gpus 0
```

The launcher uses a dedicated `.venv-abuse`; it does not use Docker's `.env`
host path settings. Set `PYTHON_BIN` if Python 3.11 is not on PATH.
For a pilot from a **different source directory**, use a separate reports
directory via a copy of `config/content-checker.json` and `--config`, or run
from a separate extracted copy. A report database is bound to one source path.

### Docker on a GPU host

Requires Docker, Compose v2 and NVIDIA Container Toolkit. Set `INPUT_DIR`
in `.env` to the staged/mounted library path; Compose mounts it read-only.
For one GPU use `GPU_DEVICES=0`; for two use `GPU_DEVICES=0,1`.

```bash
docker compose run --rm --build abuse-checker --check
docker compose run --rm abuse-checker --limit-per-gpu 25
docker compose up --build --exit-code-from abuse-checker
```

The checker recursively discovers MP4, MKV, MOV, AVI, WebM and M4V files.
Matching SHA-256 hashes are scanned once, but each file path appears in the
reports. One worker per selected GPU loads both detectors once and reuses them.
Run the same command to resume; completed results are reused when their media,
model and configuration signatures match. V2 signatures change in this release,
so allow a fresh scan; use a dedicated output folder for rollout.
Reduce `BATCH_FRAMES` if GPU memory is tight. Optional NF4 quantization requires
rechecking detection quality on a representative sample.

## What the reports show

Outputs are in `reports/` by default:

- **`unified_review.json`, `unified_review.csv`, `unified_review.xlsx`**: one row
  per source path, including timecodes and findings where flagged, plus technical
  status and human review status.
- **`catalog.jsonl`** and **`content-checker/*.json`**: full machine-readable
  evidence, coverage, timestamps, and model/config provenance.
- **`summary.json`**: aggregate counts. A completed run can still have pending,
  partial or errored videos. `progress.sqlite3` and the worker databases store
  checkpoints; keep them on durable local disk.

Default sampling is one frame every second. Flagged windows are sampled
every 0.5 seconds within a 4-second radius. NudeNet uses its 640m weights at
640-pixel inference resolution and a 0.55 flag threshold. A flag is a candidate for review, not proof. `ORANGE_REVIEW` means
a possible finding; `UNVERIFIED_NO_FLAG` means nothing was flagged on sampled
frames; `INCOMPLETE` means the scan or source could not be verified.

Playback approval remains separate. Copy `review_template.csv`, fill in only
genuine decisions, and use `--import-reviews PATH`. An approval requires a
complete scan, matching policy and file bytes, and a human who reviewed the
**full original video and audio**. A previously approved file is rehashed
before being exported as `GREEN_REVIEWED`. If media was changed in place, use
`--verify-hashes` to refresh the inventory and queue the new bytes for scanning.
Do not use the reports as a live playback gate for mutable sources without
checking that the referenced version is still current.

Optional operational commands: `--scan-only` inventories files without
inference; `--merge-only` refreshes the exports without inference;
`--retry-errors` retries failed or partial work. A normal run scans and
reports; **do not use `--scan-only` alone to perform visual screening**.

Exit codes: 0 = no detected technical failure in the requested operation,
1 = setup/worker failure, 2 = technical failure or incomplete full run,
130 = interrupted. A content flag is not a process error.

## Download reports to another machine

For caller-side video uploads with one batch prefetched during the scan, see
[BATCH-SETUP.md](BATCH-SETUP.md). Upload batches also save a caller-side
three-column abuse CSV. For the 640m rollout, see
[ABUSE-640M-UPGRADE.md](ABUSE-640M-UPGRADE.md).

See [API-SETUP.md](API-SETUP.md) for the optional private HTTPS report API and
the Windows/Linux download client. The GPU keeps its checkpoints; the caller
saves independent copies of the reports. Existing CLI commands still work.

## Verification limits

See `TEST-RESULTS.txt`. Local tests do not establish real CUDA compatibility,
speed or detection accuracy. Run the actual GPU check and a representative
pilot before processing the full library. Restrict report access and resolve
the model terms listed in `tools/content_checker/THIRD_PARTY_NOTES.md`.

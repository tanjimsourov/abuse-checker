# Continuous MP4 batches with one-batch upload prefetch

The separate batch launcher reads MP4s recursively from the **calling
machine**. It uploads up to 100 at a time. Once the first scan starts, it
uploads the next batch in the background. It saves separate JSON, CSV, Excel
and summary reports on the caller, verifies the report archive SHA-256 and ZIP
contents, then acknowledges receipt. That acknowledgement deletes **only
the temporary uploaded videos from that batch**, not the caller's originals,
other GPU folders, models, reports or logs. Failed jobs without reports retain
their uploads; technically incomplete jobs save their reports, mark the
incomplete status and continue. There is no combined library report.

Upload and scan overlap, but a slow connection or low disk can still delay the
next scan. The GPU uses one active scan and one prefetched batch; this release
starts the scanner afresh for each batch, reusing model weights on disk. It
does not guarantee a measured GPU duty cycle. Run a live pilot.

## On the GPU

Use Python 3.11 and the existing native CUDA prerequisites. Keep the same
HTTPS address, external port, certificate and Bearer auth scheme as before.
Use a rotated token; do not put a key in commands, code, or Git. The full TLS
options, upstream proxy rules and direct-listener alternative in
[API-SETUP.md](API-SETUP.md) still apply. If using a reverse proxy, also forward
`/abuse/v1/batches/` to the same service, forward Authorization, and configure
its upload limits/timeouts for the largest individual MP4. Do not make an
unprotected public listener.

```bash
cd /workspace/abuse-checker-gpu-batches
bash run-native.sh --gpus 0 --check
read -r -s -p 'Rotated abuse checker token: ' ABUSE_CHECKER_API_TOKEN; echo
export ABUSE_CHECKER_API_TOKEN
python3.11 tools/report_api.py --upload-mode --gpus 0
```

For an existing direct HTTPS listener, also supply the existing internal
mapped port, bind address, certificate chain and key as documented in
API-SETUP.md. The external port is not necessarily the internal port. Do not
replace the live service until you have staged and tested the replacement.
Check disk capacity first. By default each batch is limited to 60 GiB and an
upload must leave at least 10 GiB free (configurable with `--batch-gib` and
`--reserve-gib`). Allow space for **two** batches, model weights, and outputs.
Use a smaller `--batch-size` if needed. Report archives and logs stay in
private `api-state/` after the media is released; plan retention separately.

## On the calling Windows machine

Copy both `run_uploaded_batches.py` and `download_reports.py` from the ZIP to
the same folder. Use the same CA file and HTTPS base address. Set the new
token in the current process or your secret store. Example pilot with 100 or
fewer files from the real source folder:

```powershell
$env:ABUSE_CHECKER_API_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'Rotated token' -AsSecureString)).Password
$Api = 'https://YOUR-EXISTING-ADDRESS:EXTERNAL-PORT'
$Ca  = 'C:\path\to\your\existing\ca.pem'
$Src = 'D:\music-videos'
$Out = 'D:\abuse-checker-reports'
python .\run_uploaded_batches.py --api $Api --ca-bundle $Ca --source $Src --output $Out --max-batches 1
```

After reviewing the pilot, run the same command **without**
`--max-batches 1`. Use the same output folder to resume; it holds
`batch-plan.json` and a subfolder with the four report files for each batch.
The final batch may have fewer than 100. Source paths in the reports are
relative to your chosen source root. Keep source files unchanged during a
run. If a job fails or the GPU service restarts mid-scan, fix the error and
rerun with `--retry-failed` to retry that same batch. Partial files only become
available to scan after upload size and checksum verification. If the client
is interrupted, the server can finish the active job; rerunning the client
uses its saved plan and does not erase original videos or overwrite reports.
An incomplete report causes a nonzero final client exit code even when
later batches finish; use each batch's `summary.json` to review what happened.

No private FTP server, Vast.ai host, Windows machine or real CUDA GPU was
used in local verification.

### Caller-side import file

After each uploaded batch, the updated client saves
`<output>/<job-id>/abuse_status.csv` on the calling machine, alongside the
existing four reports. It has exactly three columns: `song_name` (filename
without .mp4), `song_path` (full path on the caller, not the GPU upload path),
and `abuse`. A completed visual scan with a flag is `1`; a completed scan
with no sampled visual flag is `0`. Incomplete scans have an empty status;
do not coerce it to zero. The CSV does not certify playback or evaluate lyrics.
For exact filenames, use CSV-aware import and treat the two path/name fields
as text, including if opening via Excel's import workflow.

The client uses the exact relative paths from its upload plan to join to the
verified GPU report. It writes the CSV before acknowledging receipt, so a
failed join or write leaves that batch's GPU uploads staged. The REST API,
report archive, batch prefetch and original files are unchanged. To compare a
new scanner version, use a **new output folder** so the caller creates fresh
job IDs rather than resuming saved runs. See [ABUSE-640M-UPGRADE.md](ABUSE-640M-UPGRADE.md).

# Live abuse CSV on the calling server

This mode processes only the MP4s listed in the original Disney-style
`WithTag` workbook, not every MP4 under the source root. It creates one
`abuse_status.csv` as soon as preflight succeeds. The caller polls the private
API once per second and publishes additional rows as individual results
are ready. Several songs can finish between polls. No batch ZIP is
downloaded in this mode. The GPU server keeps its diagnostic archive;
uploaded staging copies are released only after the caller has saved
and acknowledged the final verified results. Source MP4s are not deleted.

`song_name,artist,duration,abuse` are the only columns in the public CSV.
Name, artist and duration are copied from `title`, `artist` and `time` in the
tag workbook. A completed visual flag is `1`, a completed scan with no
flag is `0`. A technically incomplete result is blank when finalized,
never `0`. This does not inspect lyrics or certify playback.

## Install the source changes

The ZIP includes two patches. Use **one**:

- `abuse-checker-live-from-main.patch`: includes the earlier 640m update
  and applies to public main at `15bcf35f7a746fe735995c063c496222706d14fa`.
- `abuse-checker-live-after-640m.patch`: only the live additions, if you
  already applied the earlier 640m changes.

Both patches produce the same source. If you previously copied the separate
workbook export scripts, compare them rather than overwriting local changes
or applying a patch over tracked edits. The `changed-files/` folder shows
the resulting files. Use a clean branch and `git apply --check PATCHFILE`
before `git apply PATCHFILE`. Commit and push your tested changes, then
pull the resulting branch on the GPU instance and on the caller.

## On the GPU

1. Let existing jobs finish and stop the checker using its current service
   manager. Keep models, data, state directory, TLS and credentials.
2. From the existing repository, `git pull --ff-only`, then run
   `bash run-rtx3090-api.sh --check`. If you use `--config`, preflight and
   restart must use the same selected config. Don't proceed if CUDA smoke
   inference fails.
3. Restart the same service with its existing arguments. For the default
   manual reverse-proxy setup this is `bash run-rtx3090-api.sh`, with its
   token supplied privately in the process environment. Your HTTPS proxy
   must forward `/abuse/v1/batches/`, including the new results route, as
   well as the existing job and health endpoints. Don't change host/port
   or disable certificate validation.

## On the calling Windows server

Use your normal Python environment with `openpyxl>=3.1,<4` installed, and
your existing authenticated HTTPS URL and CA. The token belongs in
`ABUSE_CHECKER_API_TOKEN` as before; do not paste it in the command or Git.
Use a **new output directory** for the first live run:

```powershell
$Api = 'https://YOUR-EXISTING-ADDRESS:EXTERNAL-PORT'
$Ca = 'C:\path\to\your\existing\ca.pem'
$Src = 'D:\path\to\your\videos'
$Book = 'D:\exports\Disney Hits.xlsx'
$Out = 'D:\abuse-live\disney'
python .\run_live_abuse.py --api $Api --ca-bundle $Ca --source $Src --workbook $Book --output $Out --excel-out 'D:\exports\Disney Hits with abuse.xlsx'
```

The optional `--excel-out` creates a **new workbook** with `abuse` in **O**
once every song has a complete result; columns A–N stay intact. Rows in
the live CSV can be in completion order, not worksheet order. Open a copy
while the run is active; opening the live CSV directly in Excel on Windows
may lock it. Resume with the same command and output directory. Keep
`live-plan.json` private: it records source paths and resumable job IDs.
Use `--retry-failed` after fixing a failed or interrupted GPU job.
Changing workbook bytes or the scanner revision requires a fresh output
directory to avoid mixing results. Gate database imports on exit 0;
exit 2 means incomplete results or a limited run. If the optional Excel
output already exists, choose a new filename rather than overwriting it.

## Performance

The next upload is prefetched while the current group scans. The worker
reuses predictions for byte-identical decoded frames across both passes
while retaining the original timestamp and coverage records. Upload jobs
skip the initial full workbook export; the final audit still exists.
No detector thresholds, sample intervals or GPU quality settings were
relaxed for speed. Benchmark real files on the existing GPU: upload rate,
decode time, resolution, GPU memory and model setup still affect throughput.
Local tests used a simulated scanner for live delivery; Vast.ai throughput
and accuracy on the original MP4s were not measured.

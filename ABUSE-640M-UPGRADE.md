# Abuse checker: 640m scan profile and caller CSV

Base revision: `15bcf35f7a746fe735995c063c496222706d14fa` on GitHub main.
This is a code-only update. It does not contain model weights, media, API keys,
TLS files, or production reports. Apply the patch **or** copy the changed files,
not both. No API routes or request fields changed.

| Setting | Previous | Updated |
|---|---:|---:|
| NudeNet model | 320n | 640m |
| NudeNet inference resolution | 320 | 640 |
| NudeNet flag threshold | 0.30 | 0.55 |
| First-pass sampling | 2 s | 1 s |
| Second-pass sampling | 1 s | 0.5 s |
| Recheck radius | 4 s | 4 s |

Qwen visual violence detection is unchanged. This does not scan lyrics
or audio, and a negative recheck does not clear earlier visual evidence.
Denser sampling typically increases work. Existing frame budgets remain
enforced; technically incomplete scans must not become `0`.

## 1. Apply locally and push

From a clean local checkout, after fetching and confirming the base revision:

```bash
git switch main
git pull --ff-only
git rev-parse HEAD
git apply --check /path/to/abuse-checker-640m.patch
git apply /path/to/abuse-checker-640m.patch
git diff --check
PYTHONPATH=tools python -m unittest discover -s tests
git add ABUSE-640M-UPGRADE.md BATCH-SETUP.md README.md RTX3090-SETUP.md config/content-checker.json run_uploaded_batches.py tools/check_content.py tests/test_batch_transfer.py tests/test_caller_abuse_status.py tests/test_nudenet_640_profile.py tests/test_rtx3090_profile.py
git commit -m "Use NudeNet 640m and export caller-side abuse status"
git push origin main
```

Use the project's installed test dependencies. Stop if the patch check fails;
do not reset or overwrite local changes. Alternatively copy just the files
under `changed-files/` from the ZIP into their matching repository paths.

## 2. Update the Vast.ai GPU service

Let active uploads/scans finish (including report download and receipt), and
stop the existing API via its normal service/terminal before changing files.
Keep its state directory, ports, TLS/proxy settings, credentials, and existing
models. The commands below assume the existing checkout and default config:

```bash
cd /workspace/abuse-checker
git status --short
git rev-parse HEAD    # record this as the rollback revision
git pull --ff-only
bash run-rtx3090-api.sh --check
```

Do not proceed if the check fails. It must load both models on the GPU and
successfully run test inference. If your service uses `--config` with a
separate file, update the six settings there as well and pass that same file
to both preflight and API. Do not delete the old 320n model. If the 640m asset
cannot download automatically, obtain the official 640m.onnx from
https://github.com/notAI-tech/NudeNet/releases/tag/v3.4-weights
and place it at the configured path (default `models/nudenet/640m.onnx`).
Verify SHA-256 using `sha256sum models/nudenet/640m.onnx`; expected:
`04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb`.

Restart via the **same** service or process manager. For the standard manual
reverse-proxy setup, in the environment with the existing private token:

```bash
bash run-rtx3090-api.sh
```

For a custom bind/port, TLS listener, state directory, or config, keep the
original flags. This launcher defaults to loopback, not the external HTTPS port.
Check the public HTTPS `/health` using the existing client CA and auth. If
rolling back, stop the service, check out the recorded revision using your
usual rollback process, restore the former custom config if applicable, and
restart with the same flags. Keep the original job and report directories.

## 3. Pull and call from Windows

Use the updated `run_uploaded_batches.py` together with the repo's existing
`download_reports.py`. The existing private environment must supply
`ABUSE_CHECKER_API_TOKEN`. Use the same HTTPS URL and CA file. Example:

```powershell
$Api = 'https://YOUR-EXISTING-ADDRESS:EXTERNAL-PORT'
$Ca  = 'C:\path\to\your\existing\ca.pem'
$Src = 'D:\Application\Website\ftpPrivate\Afterdark Aug 2026\MP4'
$Out = 'D:\abuse-checker-reports\nudenet-640m-validation'
python .\run_uploaded_batches.py --api $Api --ca-bundle $Ca --source $Src --output $Out --batch-size 100 --max-batches 1
```

For the 10-song comparison choose a source tree containing those exact ten
MP4s, and use a new output directory. Remove `--max-batches 1` to process
the full folder after validation. A completed batch writes the extra file
`<output>/<job-id>/abuse_status.csv`, with `song_name,song_path,abuse`.
`1` is an automated visual flag, `0` is no flag in the sampled frames, and
a blank is unknown/incomplete. The song name is the filename stem and the
path is the caller's absolute source path. Import name and path as text.

## Accuracy acceptance

Re-run the same 10 originals and compare each output against the expected
song-level labels, not just the count. Record true/false positives and
negatives and inspect original video timestamps for mismatches. The 0.55
threshold is a trial setting; it is not calibrated for this library. A higher
threshold can suppress true flags, and denser sampling plus a different model
can surface new ones. Do not hard-code a target count or use the lyrics table
to validate a visual flag. The local software tests do not establish accuracy
on the original ten MP4s or validate Vast.ai GPU performance.

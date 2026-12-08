# Abuse checker: scan an existing GPU folder, save reports on the caller

For automatic upload of all caller-side MP4s in overlapping batches, use
[BATCH-SETUP.md](BATCH-SETUP.md) instead of this fixed-source workflow.

The replacement launcher keeps the existing HTTPS base address/port, CA
verification, and `Authorization: Bearer` header. It checks authenticated
`GET /health` first. The API job routes are for the abuse checker, not for the
old karaoke upload client. Existing karaoke commands will not work against a
replaced listener. Do not remove the old service while clients still need it.

**Do not put credentials, tokens or your TLS private key in this ZIP, Git,
or an API URL.** Rotate any exposed key. Create a separate, random token for
the new service using your secret manager (or Python's
`secrets.token_urlsafe(48)` locally), and inject it as
`ABUSE_CHECKER_API_TOKEN` on both machines. Do not reuse the old key. The Windows
CA file is for certificate verification, not a server private key.

## GPU instance: verify and launch

Extract to its own folder. Set source to the fixed directory that the GPU can
already read (a read-only mount or staged files). This API does not accept a
caller-supplied filesystem path, upload videos, connect to FTP or allow output
paths on the GPU to be chosen remotely. A pilot limit uses the same configured
folder as the full scan. For a separate pilot folder, choose a separate
`--state-dir`; the checkpoint database is bound to its source folder.

```bash
cd /workspace/abuse-checker-gpu-api
bash run-native.sh --gpus 0 --check
# Inject ABUSE_CHECKER_API_TOKEN using your existing secure settings, or:
read -r -s -p 'New abuse checker token: ' ABUSE_CHECKER_API_TOKEN; echo
export ABUSE_CHECKER_API_TOKEN
python3.11 tools/report_api.py --source '/path/to/staged-videos' --gpus 0
```

This binds to `127.0.0.1:8765` inside the instance. **If the existing HTTPS
listener is a reverse proxy**, keep its external address/port and certificate.
When ready to switch, route `/health` and `/abuse/v1/` to the private abuse-checker
listener and forward the Authorization header. Verify any access allowlist and
report-sized response limits. No new external port is needed.

**If the old app served HTTPS directly**, the new API can run with the existing
server cert/key on the same **internal** mapped port, after the old listener on
that port stops. Verify the internal port from your current config; it need not
match the external port. Keep external access restricted to your calling server
or private network. For that setup, replace the last command above with:

```bash
python3.11 tools/report_api.py --source '/path/to/staged-videos' --gpus 0 \
  --bind 0.0.0.0 --port <existing-internal-port> \
  --cert /private/path/server-chain.pem --key /private/path/server-key.pem
```

The certificate must match the HTTPS address used by the caller and chain to
its CA file. Do not disable validation. When testing alongside the old service,
stage behind a separate test listener before switching the existing port.
Keep the service running under your usual supervisor; one scan can run at a
time, independently of the caller's Windows terminal. Keep local disk space
for scanner checkpoints, snapshots and logs under `api-state/`. Keep that
directory private, and put it on durable storage if results must survive losing
the rental. Completed job downloads are saved on the caller before that risk.

## Windows caller: authenticated check and download

Copy **only** `download_reports.py` to the calling Windows machine. Python 3.11+
is enough; no third-party client dependency. Set the new token in the current
process from your secret store. In PowerShell, an interactive option is:

```powershell
$env:ABUSE_CHECKER_API_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'New abuse checker token' -AsSecureString)).Password
$Api = 'https://YOUR-EXISTING-VAST-ADDRESS:EXTERNAL-PORT'
$Ca  = 'C:\path\to\your\existing\ca.pem'
python .\download_reports.py --api $Api --ca-bundle $Ca --check
python .\download_reports.py --api $Api --ca-bundle $Ca --output .\abuse-reports --limit-per-gpu 10
```

After reviewing the pilot, run without `--limit-per-gpu` for the full library.
The client saves `unified_review.json`, `unified_review.csv`,
`unified_review.xlsx` and `summary.json` to `abuse-reports\<job-id>\` **on Windows**.
If interrupted or disconnected, rerun with `--job-id <printed-id>` to finish
downloading without starting another GPU job. Existing local results are not
overwritten. A technically incomplete scan can still save reports and returns
exit code 2; check the summary. A failed scan will not download stale reports.

## HTTP contract for a custom caller

All endpoints require a Bearer token; do not follow redirects with it.

- `GET /health` returns 200 for the new API with service `abuse-checker`. This
  proves API readiness, not real GPU inference.
- `PUT /abuse/v1/jobs/<32-lowercase-hex-job-id>` accepts JSON
  `{"limit_per_gpu": 10}` for a pilot, or `{}` for a full run. Use a client-generated
  UUID hex value. Retrying the same job ID and body does not submit again.
- `GET /abuse/v1/jobs/<job-id>` returns state and a reports-available flag.
- `GET /abuse/v1/jobs/<job-id>/reports.zip` downloads the job's report snapshot.

Tested locally with a disposable HTTPS certificate and simulated scan results.
Actual Vast.ai port mapping, server certificate/configuration, Windows setup
and the real GPU pilot still require verification at deployment.

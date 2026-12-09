# Scan one entire folder and reuse completed API results

Run the caller against one top-level folder. It searches its regular
files and subfolders for MP4s (including uppercase .MP4), without
following symlinks or Windows junctions. Videos need not be in Excel.
The run writes a single live `abuse_status.csv` on the caller; no batch ZIP
is downloaded. Rows include `song_name,artist,duration,abuse`, no paths.
When a verified prior result exists, its row is included without an
upload or a GPU scan. Identical copies within one group share the upload
and scan but each get a CSV row. Incomplete results stay blank, not 0.
Folders or file permissions that prevent reliable enumeration cause an
error rather than a silently incomplete catalog.

## Apply one patch

- `abuse-checker-folder-from-main.patch` applies to original public main
  `15bcf35f7a746fe735995c063c496222706d14fa`. It includes the 640m and live changes.
- `abuse-checker-folder-after-live.patch` applies if the previous live
  update is already applied. If you only applied the 640m update, use
  `abuse-checker-folder-after-640m.patch`.

Use `git apply --check PATCHFILE` and then `git apply PATCHFILE`, not all
three. Review local changes before applying or copying files. Commit and
push your chosen update, then pull on the GPU and caller. See
`LIVE-ABUSE-SETUP.md` for GPU readiness, the existing HTTPS/CA/private token
configuration and restart. The cache uses the existing
`/abuse/v1/batches/` proxy route. Keep the API state directory and its
`result-cache.sqlite3` across restarts.

## On the calling server

Use a new output folder for the first folder-mode run. Windows example:

```powershell
$Api = 'https://YOUR-EXISTING-ADDRESS:EXTERNAL-PORT'
$Ca = 'C:\path\to\your\existing\ca.pem'
$Src = 'D:\path\to\your\top-level-video-folder'
$Out = 'D:\abuse-reports\whole-folder'
python .\run_folder_abuse.py --api $Api --ca-bundle $Ca --source $Src --output $Out
```

If you have a tag export, add `--workbook 'D:\exports\Disney Hits.xlsx'`
to use its metadata where filenames uniquely match. It does **not** limit
folder coverage. Otherwise the caller obtains embedded title, artist
and duration via local `ffprobe` (set `--ffprobe` to the executable if
needed). If a title is absent it uses the filename without .mp4. Missing
artist or duration stays blank rather than being guessed. This mode is
for the whole-folder CSV. To write column O for one exact tag workbook,
use `run_live_abuse.py --workbook ... --excel-out ...` as before, or
join the matching catalog metadata with the CSV only if those keys are
unique (never by row order).

An interrupted run resumes with the same command and output folder. After
a finished run, add `--refresh` to discover additions, changes and removals
and rebuild the single CSV for the current source folder. Use a fresh
output directory instead if you want to keep the previous CSV. Keep
`folder-plan.json` and `.selection-*.json` private; they contain resume
state and source paths, not the shared CSV. Do not keep the live CSV open
in Excel while Windows is replacing it; open a copy.

Cache hits require the same MP4 bytes (SHA-256), the active scanner
signature, and a complete, nonconflicting result saved by this API.
Renamed unchanged files can be reused. Changed files, changed model/config,
incomplete scans and older jobs without verifiable results are not reused.
When available, the API imports its previously finalized live receipts
from the same state directory on startup. It never assumes that a name
match alone proves two videos are identical. The caller still reads the
bytes once to compute the digest. Local tests verified an unchanged rerun
did zero uploads and a modified file was sent to the scanner again.

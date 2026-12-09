"""Produce a path-free abuse CSV and append column O to a WithTag workbook."""
from __future__ import annotations

import argparse
import csv
from datetime import time, timedelta
import os
from pathlib import Path
import sys
import tempfile
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from merge_abuse_status import StatusIndex, add_abuse_column

FIELDS = ('song_name', 'artist', 'duration', 'abuse')
WITH_TAG = ('title', 'album', 'artist', 'time', 'genre', 'tempo', 'filename',
            'year', 'language', 'isdl', 'label', 'vocal', 'instrumental', 'tag')


def duration_text(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, time):
        return value.isoformat(timespec='microseconds' if value.microsecond else 'seconds')
    if isinstance(value, timedelta) and value >= timedelta():
        seconds = value.days * 86400 + value.seconds
        suffix = f'.{value.microseconds:06d}' if value.microseconds else ''
        return f'{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}{suffix}'
    raise ValueError('Expected duration text or an Excel time in column D.')


def prepare_catalog(sheet, statuses):
    headers = tuple(str(sheet.cell(1, col).value or '').strip().lower() for col in range(1, 15))
    if headers != WITH_TAG or sheet.max_column != 14:
        raise ValueError('Expected the original Disney Hits WithTag layout in columns A:N; O must be unused.')
    data = []
    keys = set()
    for n, raw in enumerate(sheet.iter_rows(min_row=2, max_col=14, values_only=True), 2):
        if all(value is None or value == '' for value in raw):
            continue
        title, artist = raw[0], raw[2]
        if (not isinstance(title, str) or not isinstance(artist, str)
                or not title.strip() or not artist.strip()):
            raise ValueError(f'Row {n}: missing title or artist.')
        duration = duration_text(raw[3])
        key = title.strip().casefold(), artist.strip().casefold(), duration
        if key in keys:
            raise ValueError(f'Row {n}: duplicate title, artist and duration; the path-free join is not unique.')
        keys.add(key)
        data.append((n, title, artist, duration))
    counts = add_abuse_column(sheet, statuses)
    rows = [(title, artist, duration, sheet.cell(n, 15).value)
            for n, title, artist, duration in data]
    return counts, rows


def export(source, status_files, csv_out, xlsx_out, *, allow_partial=False):
    source, csv_out, xlsx_out = map(Path, (source, csv_out, xlsx_out))
    if (source.suffix.lower(), csv_out.suffix.lower(), xlsx_out.suffix.lower()) != ('.xlsx', '.csv', '.xlsx'):
        raise ValueError('Use an XLSX source, a CSV output, and an XLSX output.')
    for output in (csv_out, xlsx_out):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f'Choose a new output path; {output.name} already exists.')
        if not output.parent.is_dir():
            raise ValueError(f'Create the output directory for {output.name} first.')
    book = load_workbook(source)
    temp = []
    try:
        if 'WithTag' not in book.sheetnames:
            raise ValueError('WithTag sheet not found.')
        counts, rows = prepare_catalog(book['WithTag'], StatusIndex.read(status_files))
        if not allow_partial and counts['matched'] != len(rows):
            return counts, False
        for output in (csv_out, xlsx_out):
            fd, name = tempfile.mkstemp(dir=output.parent, suffix=output.suffix)
            os.close(fd)
            temp.append(Path(name))
        with temp[0].open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        book.save(temp[1])
        with temp[1].open('r+b') as stream:
            os.fsync(stream.fileno())
        publish = os.rename if os.name == 'nt' else os.link
        publish(temp[0], csv_out)
        publish(temp[1], xlsx_out)
        return counts, True
    finally:
        book.close()
        for path in temp:
            path.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True, type=Path, help='Original 14-column tagged workbook')
    ap.add_argument('--scan-status', required=True, action='append', type=Path,
                    help='Internal per-batch abuse_status.csv from the scan; repeat for several batches')
    ap.add_argument('--csv-out', required=True, type=Path, help='New path-free abuse_status.csv')
    ap.add_argument('--excel-out', required=True, type=Path, help='New tagged workbook with abuse in O')
    ap.add_argument('--allow-partial', action='store_true', help='Write blanks for unresolved rows; still exits 2')
    a = ap.parse_args(argv)
    try:
        counts, written = export(a.input, a.scan_status, a.csv_out, a.excel_out,
                                 allow_partial=a.allow_partial)
    except (OSError, ValueError, csv.Error, InvalidFileException, BadZipFile) as exc:
        print(f'Catalog export: {exc}', file=sys.stderr)
        return 1
    print(', '.join(f'{k}={counts[k]}' for k in ('matched', 'incomplete', 'unmatched', 'ambiguous')))
    if not written:
        print('No outputs saved. Use scan results for the same songs.')
    return 0 if counts['matched'] == counts.total() else 2


if __name__ == '__main__':
    raise SystemExit(main())

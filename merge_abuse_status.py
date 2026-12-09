"""Append one abuse column to a caller's tagged song workbook."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
import csv
import ntpath
import os
from pathlib import Path
import posixpath
import sys
import tempfile


def full_path_key(value):
    """Normalize Windows separators/case without folding Linux paths."""
    if value.startswith('/') and not value.startswith('//'):
        return 'posix', posixpath.normpath(value)
    drive, tail = ntpath.splitdrive(value)
    if drive and (tail.startswith(('\\', '/')) or drive.startswith(('\\\\', '//'))):
        return 'win', ntpath.normcase(ntpath.normpath(value))
    return None


class StatusIndex:
    def __init__(self):
        self.paths = {}
        self.filenames = defaultdict(list)

    @classmethod
    def read(cls, csv_paths):
        index = cls()
        expected = {'song_name', 'song_path', 'abuse'}
        for path in csv_paths:
            path = Path(path)
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                fields = reader.fieldnames or []
                if len(fields) != 3 or set(fields) != expected:
                    raise ValueError(f'{path.name}: expected song_name,song_path,abuse headers.')
                for row in reader:
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError(f'{path.name}:{reader.line_num}: malformed CSV row.')
                    value = row['abuse'].strip()
                    key = full_path_key(row['song_path'])
                    if not key or value not in {'0', '1', ''}:
                        raise ValueError(f'{path.name}:{reader.line_num}: require an absolute path and 0, 1 or blank.')
                    status = int(value) if value else None
                    if key in index.paths:
                        if index.paths[key] != status:
                            raise ValueError(f'{path.name}:{reader.line_num}: Conflicting CSV results for the same path.')
                        continue
                    kind, normalized = key
                    base = ntpath.basename(normalized) if kind == 'win' else posixpath.basename(normalized)
                    if not base.lower().endswith('.mp4'):
                        raise ValueError(f'{path.name}:{reader.line_num}: song_path must point to an MP4.')
                    index.paths[key] = status
                    index.filenames[(kind, base)].append(key)
        if not index.paths:
            raise ValueError('No song rows in the supplied abuse_status CSV files.')
        return index

    def lookup(self, value):
        if not isinstance(value, str) or not value.strip():
            return 'unmatched', None
        key = full_path_key(value)
        if key is not None:
            keys = [key] if key in self.paths else []
        elif '/' not in value and '\\' not in value and not ntpath.splitdrive(value)[0]:
            keys = [*self.filenames.get(('win', ntpath.normcase(value)), ()),
                    *self.filenames.get(('posix', value), ())]
        else:  # Never guess from the basename of a relative directory path.
            keys = []
        if len(keys) != 1:
            return ('ambiguous' if keys else 'unmatched'), None
        status = self.paths[keys[0]]
        return ('incomplete' if status is None else 'matched'), status


def add_abuse_column(sheet, statuses, *, labels=False, require_all=False):
    """Add one column to an existing openpyxl sheet; return outcome counts."""
    from openpyxl.utils.cell import get_column_letter, range_boundaries

    headers = defaultdict(list)
    for cell in sheet[1]:
        if isinstance(cell.value, str):
            headers[cell.value.strip().lower()].append(cell.column)
    if headers['abuse']:
        raise ValueError('This sheet already has an abuse column. Use the original tag export.')
    if (not headers['filename'] and not headers['song_path']) or any(
            len(headers[h]) > 1 for h in ('filename', 'song_path')):
        raise ValueError('Expected a unique filename and/or song_path in header row 1.')
    path_col = (headers['song_path'] or [None])[0]
    file_col = (headers['filename'] or [None])[0]
    last = sheet.max_column
    if last >= 16384:
        raise ValueError('No Excel column is available to append abuse.')
    rows = {}
    names = Counter()
    counts = Counter()
    for n, row in enumerate(sheet.iter_rows(min_row=2, max_col=last, values_only=True), 2):
        if all(v is None or v == '' for v in row):
            continue
        path = row[path_col-1] if path_col else None
        value = path if path not in (None, '') else row[file_col-1] if file_col else None
        name = None
        if isinstance(value, str) and value:
            name = ntpath.normcase(ntpath.basename(value))
            names[name] += 1
        rows[n] = (path, value, name)
    if not rows:
        raise ValueError('No song rows under the workbook header.')
    resolved = {}
    for n, (path, value, name) in rows.items():
        # A dedicated song_path is authoritative and must be absolute.
        absolute = isinstance(value, str) and full_path_key(value)
        if path not in (None, '') and not absolute:
            outcome, flag = 'unmatched', None
        elif not absolute and name and names[name] > 1:
            outcome, flag = 'ambiguous', None
        else:
            outcome, flag = statuses.lookup(value)
        counts[outcome] += 1
        resolved[n] = ('abuse' if flag else 'not-abuse') if labels and flag is not None else flag
    if require_all and counts['matched'] != len(rows):
        return counts

    column = last + 1
    head = sheet.cell(1, column, 'abuse')
    previous = sheet.cell(1, last)
    head._style = copy(previous._style)
    sheet.column_dimensions[get_column_letter(column)].width = 13
    for n, value in resolved.items():
        if value is not None:
            cell = sheet.cell(n, column, value)
            cell._style = copy(sheet.cell(n, last)._style)
            cell.number_format = 'General'
    if sheet.auto_filter.ref:
        left, top, right, bottom = range_boundaries(sheet.auto_filter.ref)
        if top == 1 and right == last:
            sheet.auto_filter.ref = f'{get_column_letter(left)}{top}:{get_column_letter(column)}{bottom}'
    return counts


def merge_workbook(input_file, output_file, statuses, *, sheet_name='WithTag',
                   labels=False, require_all=False):
    """Save a separate XLSX copy without replacing the original or any prior output."""
    from openpyxl import load_workbook

    source, output = Path(input_file), Path(output_file)
    if source.suffix.lower() != '.xlsx' or output.suffix.lower() != '.xlsx':
        raise ValueError('Input and output must be .xlsx files.')
    if source.resolve() == output.resolve() or output.exists() or output.is_symlink():
        raise FileExistsError('Choose a new output filename; no existing workbook was modified.')
    book = load_workbook(source)
    try:
        if sheet_name not in book.sheetnames:
            raise ValueError(f'Sheet {sheet_name!r} not found. Set --sheet to the tab name.')
        counts = add_abuse_column(book[sheet_name], statuses, labels=labels, require_all=require_all)
        if require_all and counts['matched'] != counts.total():
            return counts, False
        fd, name = tempfile.mkstemp(dir=output.parent, prefix='.abuse-merge-', suffix='.xlsx')
        os.close(fd)
        try:
            book.save(name)
            with open(name, 'r+b') as file:
                os.fsync(file.fileno())
            if os.name == 'nt':
                os.rename(name, output)  # Windows refuses to replace an existing file.
            else:
                os.link(name, output)  # Publish atomically without replacing a file.
        finally:
            Path(name).unlink(missing_ok=True)
    finally:
        book.close()
    return counts, True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='Original tagged XLSX workbook')
    parser.add_argument('--output', required=True, type=Path, help='New XLSX output path')
    parser.add_argument('--status', required=True, action='append', type=Path,
                        help='Path to abuse_status.csv; repeat for multiple batches')
    parser.add_argument('--sheet', default='WithTag')
    parser.add_argument('--labels', action='store_true', help='Write abuse/not-abuse rather than 1/0')
    parser.add_argument('--require-all', action='store_true', help='Write nothing unless every row has a status')
    args = parser.parse_args(argv)
    try:
        counts, written = merge_workbook(
            args.input, args.output, StatusIndex.read(args.status), sheet_name=args.sheet,
            labels=args.labels, require_all=args.require_all)
    except (OSError, ValueError, csv.Error) as exc:
        print(f'Abuse merge: {exc}', file=sys.stderr)
        return 1
    print(', '.join(f'{key}={counts[key]}' for key in ('matched', 'incomplete', 'unmatched', 'ambiguous')))
    print(f'Saved {args.output}' if written else 'No workbook written: not every song has a status.')
    return 0 if counts['matched'] == counts.total() else 2


if __name__ == '__main__':
    raise SystemExit(main())

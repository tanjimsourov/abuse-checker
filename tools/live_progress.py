"""Compact, authenticated progress payloads for upload jobs."""
import hashlib
import json
from pathlib import Path

from check_content import write


def publish_asset(folder, asset_id, signature, result):
    if result.get('status') != 'complete':
        return
    status = result.get('review_status')
    if status not in ('ORANGE_REVIEW', 'UNVERIFIED_NO_FLAG'):
        return
    write(Path(folder)/f'{asset_id}.json', {
        'signature': signature, 'abuse': int(bool(result.get('findings')) or status == 'ORANGE_REVIEW'),
    })


def snapshot_digest(signature, rows):
    data = json.dumps([signature, rows], sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def pending_rows(folder, inventory):
    rows = []
    signature = None
    by_digest = {}
    for slot, rec in enumerate(inventory):
        digest = rec['sha256']
        if digest not in by_digest:
            try:
                by_digest[digest] = json.loads((folder/f'{digest}.json').read_text(encoding='utf-8'))
            except FileNotFoundError:
                by_digest[digest] = None
        record = by_digest[digest]
        if record is None:
            continue
        signature = record['signature'] if signature is None else signature
        if record['signature'] != signature:
            raise ValueError('The current live results contain different scanner revisions.')
        rows.append({'slot': slot, 'sha256': digest, 'abuse': record['abuse']})
    return signature, rows


def final_snapshot(reports, inventory):
    result = json.loads((reports/'unified_review.json').read_text(encoding='utf-8'))
    by_path = {r['source']: r for r in result}
    if len(by_path) != len(result) or by_path.keys() != {r['path'] for r in inventory}:
        raise ValueError('Final report paths do not match the uploaded files.')
    signature = json.loads((reports/'summary.json').read_text(encoding='utf-8'))['signature']
    rows = []
    for slot, rec in enumerate(inventory):
        row = by_path[rec['path']]
        complete = (row['source_integrity'] == 'matching_attributes'
                    and row['visual_status'] == 'complete')
        abuse = {'ORANGE_REVIEW': 1, 'UNVERIFIED_NO_FLAG': 0}.get(row['content_status']) if complete else None
        if abuse is not None and row['asset_id'] != rec['sha256']:
            raise ValueError('Final report digest does not match the uploaded file.')
        rows.append({'slot': slot, 'sha256': rec['sha256'], 'abuse': abuse})
    return {'signature': signature, 'rows': rows, 'live_sha256': snapshot_digest(signature, rows)}

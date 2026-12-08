import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from catalog import (REVIEW_FIELDS, append_event, connect, export, import_reviews,
                     init_master, inventory)
from check_content import sha


class ScanOnlyReleaseTests(unittest.TestCase):
    def test_dispatch_rejects_media_creation_mode_before_running(self):
        with tempfile.TemporaryDirectory() as work:
            cli = Path(__file__).resolve().parents[1] / 'tools' / 'gpu_dispatch.py'
            p = subprocess.run([sys.executable, str(cli), '--mode', 'remediate'],
                               cwd=work, capture_output=True, text=True, timeout=10)
            self.assertEqual(p.returncode, 2, p.stderr)
            self.assertIn('invalid choice', p.stderr)
            self.assertIn('remediate', p.stderr)

    def test_reviewed_export_checks_current_bytes_even_when_attributes_match(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            inputs = root/'inputs'; inputs.mkdir()
            source = inputs/'sample.mp4'; source.write_bytes(b'first version')
            out = root/'reports'
            policy = 'test-policy'; sig = 'test-signature'
            aid = sha(source)
            with connect(out/'catalog.sqlite3') as db:
                init_master(db)
                inventory(db, inputs, [source])
                append_event(db, aid, sig, 'visual', 'complete',
                             {'status':'complete','review_status':'UNVERIFIED_NO_FLAG'}, '0')
                reviews = root/'reviews.csv'
                with reviews.open('w', newline='') as file:
                    writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
                    writer.writeheader()
                    writer.writerow(dict(asset_id=aid, decision='APPROVED',
                                         reviewer='Fixture', scope='full_video_and_audio',
                                         reason='Fixture decision', policy_version=policy))
                import_reviews(db, reviews, policy)
                self.assertEqual(export(db,out,sig,policy)['playback_eligible'],1)
                st = source.stat()
                source.write_bytes(b'other version')
                os.utime(source, ns=(st.st_atime_ns, st.st_mtime_ns))
                inventory(db, inputs, [source])
                self.assertEqual(export(db,out,sig,policy)['playback_eligible'],0)
                row = json.loads((out/'catalog.jsonl').read_text())
                self.assertEqual(row['content_status'],'INCOMPLETE')
                self.assertEqual(row['source_integrity'],'changed')

    def test_consolidated_json_lists_flagged_and_pending_paths(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work); out = root/'reports'
            a, b = root/'a.mp4', root/'b.mp4'
            a.write_bytes(b'one'); b.write_bytes(b'two')
            with connect(out/'catalog.sqlite3') as db:
                init_master(db)
                inventory(db, root, [a,b])
                append_event(db, sha(a), 'test-sig', 'visual', 'complete', {
                    'status':'complete', 'review_status':'ORANGE_REVIEW',
                    'findings':[{'timestamp_s':1.5,'label':'fixture'}]}, '0')
                export(db, out, 'test-sig', 'test-policy')
            rows = {Path(row['source']).name: row for row in
                    json.loads((out/'unified_review.json').read_text())}
            self.assertEqual(rows['a.mp4']['findings'][0]['timestamp_s'],1.5)
            self.assertEqual(rows['a.mp4']['content_status'],'ORANGE_REVIEW')
            self.assertEqual(rows['b.mp4']['content_status'],'INCOMPLETE')
            self.assertFalse(any(r['playback_eligible'] for r in rows.values()))
            self.assertEqual(a.read_bytes(),b'one')
            self.assertEqual(b.read_bytes(),b'two')
            self.assertFalse(list(out.rglob('*.mp4')))

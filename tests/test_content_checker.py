import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from check_content import screen
from catalog import record_status, safe_cell
from content_checker.visual import sampling_times, merge_windows, _yes_no_answer, VisualAnalyzer


class Checks(unittest.TestCase):
    def test_dense_pass_preserves_flags(self):
        analyzer = object.__new__(VisualAnalyzer)
        analyzer.cfg = {}
        analyzer.detectors = [SimpleNamespace(categories=['nudity', 'physical_fighting', 'graphic_injury_or_weapon_attack'])]
        hit = {'category':'nudity', 'timestamp_s':5, 'pass':1}
        with patch.object(analyzer, '_run_pass', side_effect=[([hit], {'status':'complete','errors':[]}), ([], {'status':'complete','errors':[]})]) as run:
            report = analyzer.analyse(Path('clip.mp4'), 20)
        self.assertEqual(report['review_status'], 'ORANGE_REVIEW')
        self.assertEqual(report['findings'], [hit])
        self.assertGreater(len(run.call_args_list[1].args[1]), 0)
        self.assertEqual(record_status('matching_attributes',
                         {'status':'complete','payload':report},None),'ORANGE_REVIEW')

    def test_report_formula_escape(self):
        self.assertEqual(safe_cell('=formula.mp4'), "'=formula.mp4")
        self.assertEqual(safe_cell(' +formula.mp4'), "' +formula.mp4")
        self.assertEqual(safe_cell('normal.mp4'), 'normal.mp4')

    def test_sample_budget_covers_end(self):
        points = sampling_times(3600, 2, 10)
        self.assertEqual(len(points), 10)
        self.assertGreater(points[-1], 3599)
        self.assertEqual(merge_windows([(-3,4),(2,8),(15,25)],20), [[0,8],[15,20]])
        with self.assertRaises(ValueError): _yes_no_answer('maybe', 'violence')

    def test_cache_and_failure(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)/'clip.mp4'; source.write_bytes(b'first')
            cfg = {'reports':d}
            class Fake:
                count = 0
                def analyse(self, *_):
                    self.count += 1
                    return {'status':'complete','review_status':'UNVERIFIED_NO_FLAG'}
            fake = Fake()
            probe = SimpleNamespace(stdout=json.dumps({'streams':[{'codec_type':'video'}], 'format':{'duration':'10'}}))
            with patch('check_content.subprocess.run', return_value=probe):
                screen(source,cfg,'v1',fake); screen(source,cfg,'v1',fake)
                self.assertEqual(fake.count,1)
                # A damaged cache file must be regenerated, not reused.
                cached = screen(source,cfg,'v1',fake)
                Path(cached['report_file']).write_text('{broken')
                screen(source,cfg,'v1',fake)
                self.assertEqual(fake.count,2)
                source.write_bytes(b'changed'); screen(source,cfg,'v1',fake)
                screen(source,cfg,'v2',fake); self.assertEqual(fake.count,4)
            with patch('check_content.subprocess.run', side_effect=RuntimeError('decode failed')):
                r=screen(source,cfg,'v3',fake)
                self.assertEqual(r['status'],'error')

if __name__ == '__main__': unittest.main()

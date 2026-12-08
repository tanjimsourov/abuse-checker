from pathlib import Path
import tempfile
import unittest
from run_checker import exclusive_run, source_files


class StandaloneTests(unittest.TestCase):
    def test_input_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'folder').mkdir()
            (root/'folder'/'song.MP4').write_bytes(b'media')
            (root/'other.txt').write_bytes(b'text')
            (root/'link.mp4').symlink_to(root/'folder'/'song.MP4')
            self.assertEqual(source_files(root), [root/'folder'/'song.MP4'])
            with self.assertRaises(ValueError):
                source_files(root/'other.txt')

    def test_report_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with exclusive_run(Path(tmp)):
                with self.assertRaises(RuntimeError):
                    with exclusive_run(Path(tmp)):
                        pass
            with exclusive_run(Path(tmp)):
                pass

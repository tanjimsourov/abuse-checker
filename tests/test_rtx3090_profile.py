import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class ProfileTests(unittest.TestCase):
    def test_profile_defaults_and_overrides_without_touching_launchers(self):
        if not shutil.which('bash'):
            self.skipTest('bash required')
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            home=Path(tmp)
            shutil.copy2(root/'run-rtx3090-api.sh',home)
            (home/'run-native.sh').write_text('printf "%%s" "$CPU_THREADS/$BATCH_FRAMES/$QWEN_QUANTIZATION/$*"\n'.replace('%%','%'))
            env=dict(os.environ)
            for name in ('CPU_THREADS','BATCH_FRAMES','QWEN_QUANTIZATION'):
                env.pop(name,None)
            cmd=['bash',str(home/'run-rtx3090-api.sh'),'--check']
            a=subprocess.run(cmd,env=env,capture_output=True,text=True,check=True)
            self.assertTrue(a.stdout.endswith('4/2/none/--gpus 0 --check'),a.stdout)
            b=subprocess.run(cmd,env={**env,'CPU_THREADS':'2','BATCH_FRAMES':'4'},capture_output=True,text=True,check=True)
            self.assertTrue(b.stdout.endswith('2/4/none/--gpus 0 --check'),b.stdout)

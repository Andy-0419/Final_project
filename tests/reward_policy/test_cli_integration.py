"""Real frozen-model CLI smoke tests. Run separately from pure unit tests."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]


class CLIIntegrationTests(unittest.TestCase):
    def run_cli(self,*args):
        env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1')
        result=subprocess.run([sys.executable,'end_to_end/cli.py','--text','I feel lonely.',*args],
                              cwd=ROOT,env=env,capture_output=True,encoding='utf-8',timeout=180)
        self.assertEqual(result.returncode,0,result.stderr)
        return result.stdout

    def test_default_reward_raw_top5(self):
        output=self.run_cli()
        self.assertIn('Action mode: raw',output)
        self.assertIn('Selected Action: C',output)
        self.assertEqual(sum(line.startswith('  ') and '. C' in line for line in output.splitlines()),5)

    def test_legacy_none_and_modes(self):
        for mode in ('raw','normalized','medoid'):
            with self.subTest(mode=mode):
                output=self.run_cli('--policy','none','--action-mode',mode)
                self.assertIn('Action mode: '+mode,output)
                self.assertIn('No action selection or ranking.',output)
                self.assertNotIn('Selected Action:',output)
                self.assertEqual(sum(line.split(' |')[0].strip().isdigit() for line in output.splitlines()),16)

    def test_invalid_topk_fails(self):
        result=subprocess.run([sys.executable,'end_to_end/cli.py','--top-k','0'],cwd=ROOT,
                              capture_output=True,encoding='utf-8',timeout=180)
        self.assertNotEqual(result.returncode,0)
        self.assertIn('--top-k must be in 1..16',result.stderr)


if __name__=='__main__':
    unittest.main()

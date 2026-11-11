"""Real CLI wiring with deliberately missing credentials; never calls the API."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]


class CLIGenerationTests(unittest.TestCase):
    def test_failed_turn_retry_keeps_one_user_and_no_assistant(self):
        with tempfile.TemporaryDirectory() as tmp:
            env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1')
            env.pop('OPENAI_API_KEY',None)
            completed=subprocess.run([sys.executable,'end_to_end/cli.py','--interactive','--log-dir',tmp],
                                     input='I feel lonely.\n/retry\n/exit\n',text=True,encoding='utf-8',
                                     capture_output=True,cwd=ROOT,env=env,timeout=180)
            self.assertEqual(completed.returncode,0,completed.stderr)
            self.assertIn('OPENAI_API_KEY is missing',completed.stdout)
            files=list(Path(tmp).glob('*.jsonl'))
            self.assertEqual(len(files),1)
            events=[json.loads(line) for line in files[0].read_text(encoding='utf-8').splitlines()]
            self.assertEqual(sum(e['event']=='user_message' for e in events),1)
            self.assertEqual(sum(e['event']=='generation_request' for e in events),2)
            self.assertEqual(sum(e['event']=='error' for e in events),2)
            self.assertEqual(sum(e['event']=='assistant_message' for e in events),0)
            self.assertEqual(events[-1]['event'],'session_end')
            self.assertEqual(events[-1]['history'],[dict(role='user',content='I feel lonely.')])
            decisions=[e for e in events if e['event']=='policy_decision']
            self.assertTrue(all(e['context_window_size']==1 and e['history_length']==1 for e in decisions))
            self.assertTrue(all(e['predictor_context']=='user: I feel lonely.' for e in decisions))

    def test_generation_without_selection_is_rejected(self):
        completed=subprocess.run([sys.executable,'end_to_end/cli.py','--interactive','--policy','none'],
                                 cwd=ROOT,text=True,capture_output=True,encoding='utf-8',timeout=180)
        self.assertNotEqual(completed.returncode,0)
        self.assertIn('Generation requires --policy reward',completed.stderr)


if __name__=='__main__': unittest.main()

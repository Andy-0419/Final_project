"""Display flags cannot change Predictor values or LLM Hybrid Prompt content."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest

from end_to_end.cli import table,policy_table
from generator.cluster_prompt_builder import load_representatives,build_prompt
from policy import select_action
from reward import score_actions

ROOT=Path(__file__).resolve().parents[2]


class DemoDisplayTests(unittest.TestCase):
    def test_hidden_by_default_opt_in_shows_description(self):
        row=dict(action_id=0,action_mode='raw',action_vector_norm=.5,label_for_humans_only='PRIVATE_CLUSTER_LABEL',
                 expansion=.2,question_probability=.3,termination_probability=.1,
                 engagement_class=1,engagement_probabilities=[.2,.5,.3],valence_class=2,valence_probabilities=[.1,.3,.6])
        rows=[dict(row,action_id=i) for i in range(16)]
        policy=select_action(score_actions(rows))
        metadata={i:dict(label_for_humans_only='PRIVATE_CLUSTER_LABEL') for i in range(16)}
        for show in (False,True):
            buffer=io.StringIO()
            with redirect_stdout(buffer):
                table(rows,show_cluster_details=show)
                policy_table(policy,metadata,5,show_cluster_details=show)
            self.assertEqual('PRIVATE_CLUSTER_LABEL' in buffer.getvalue(),show)

    def test_hybrid_messages_unchanged_from_previous_experiment(self):
        path=ROOT/'experiments/llm_generation_v0/results/comparison.json'
        document=json.loads((ROOT/'end_to_end/metadata/action_bank_k16_v02.json').read_text(encoding='utf-8'))
        metadata={r['action_id']:r for r in document['actions']}
        representatives=load_representatives()
        for row in json.loads(path.read_text(encoding='utf-8')):
            actual=build_prompt(row['history'],row['selected_action_id'],metadata,representatives)
            self.assertEqual(actual['messages'],row['messages'])


if __name__=='__main__': unittest.main()

"""API-free session, staged observation, exact formatting and failure tests."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from dashboard.service import DashboardService
from dashboard.views import policy_panels
from generator.config import GenerationConfig
from generator.openai_generator import GenerationError
from policy import select_action
from reward import score_actions


class FakePipeline:
    action_mode='raw'
    metadata={i:dict(action_id=i,cluster_id=i,label_for_humans_only=f'Interpretation {i}') for i in range(16)}
    def __init__(self): self.calls=[]
    def infer_policy(self,turns):
        self.calls.append(turns)
        rows=[dict(action_id=i,action_mode='raw',expansion=-.16+i*.01,question_probability=.04,
                   termination_probability=.03,engagement_probabilities=[.1,.6,.3],
                   valence_probabilities=[.5-i*.02,.2,.3+i*.02]) for i in range(16)]
        return select_action(score_actions(rows))


class MockGenerator:
    config=GenerationConfig()
    def __init__(self): self.calls=[]; self.fail=False
    def generate_response(self,messages):
        self.calls.append(messages)
        if self.fail: raise GenerationError('Mock API error; no successful response')
        return 'Mock assistant response for offline testing.'


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.pipeline=FakePipeline(); self.generator=MockGenerator()
        self.service=DashboardService(self.pipeline,self.generator,{},self.tmp.name)
        self.token=self.service.new_token()

    def tearDown(self):
        self.service.close(); self.tmp.cleanup()

    def test_policy_is_visible_before_llm_and_inference_not_repeated(self):
        stream=self.service.stream(self.token,'first user')
        user=next(stream)
        self.assertEqual(user['history'],[dict(role='user',content='first user')])
        self.assertIn('Awaiting a turn',user['selected'])
        policy=next(stream)
        self.assertEqual(len(self.pipeline.calls),1)
        self.assertEqual(len(self.generator.calls),0)
        self.assertTrue(policy['busy'])
        self.assertIn('Rank 1 / 16',policy['selected'])
        self.assertEqual(policy['ranking'].count('<tr>'),5)  # header + ranks 2..5
        done=next(stream)
        with self.assertRaises(StopIteration): next(stream)
        self.assertEqual(len(done['history']),2)
        self.assertEqual(len(self.pipeline.calls),1)
        self.assertEqual(len(self.generator.calls),1)

    def test_multiturn_window_matches_existing_context(self):
        for i in range(4): list(self.service.stream(self.token,f'user {i}'))
        turns=self.pipeline.calls[-1]
        self.assertEqual(len(turns),6)
        self.assertEqual(turns[0]['role'],'agent')
        self.assertEqual(turns[-1],dict(role='user',text='user 3'))
        self.assertEqual(len(self.service._entry(self.token).session.history),8)
        self.assertEqual(self.generator.calls[-1][-1],dict(role='user',content='user 3'))

    def test_clear_and_browser_session_isolation(self):
        other=self.service.new_token()
        list(self.service.stream(self.token,'one'))
        list(self.service.stream(other,'two'))
        self.assertNotEqual(self.service._entry(self.token).session.history,self.service._entry(other).session.history)
        closed_log=self.service._entry(self.token).session.log_path
        new,view=self.service.clear(self.token)
        self.assertNotEqual(new,self.token)
        self.assertEqual(view['history'],[])
        self.assertIn('Awaiting a turn',view['selected'])
        self.assertNotIn(self.token,self.service._sessions)
        self.assertEqual(self.service._entry(other).session.history[0]['content'],'two')
        self.assertIn('session_end',closed_log.read_text(encoding='utf-8'))

    def test_api_failure_then_retry_preserves_one_user(self):
        representatives=['Actual representative one','Actual representative two','Actual representative three']
        self.service.runner.representatives={15:representatives}
        self.generator.fail=True
        failed=list(self.service.stream(self.token,'retry this'))[-1]
        self.assertEqual(len(failed['history']),1)
        self.assertTrue(failed['retry'])
        self.assertIn('응답 실패',failed['status'])
        self.generator.fail=False
        success=list(self.service.stream(self.token,retry=True))[-1]
        self.assertEqual(len(success['history']),2)
        session=self.service._entry(self.token).session
        self.assertEqual(len(session.turns),1)
        self.assertIsNone(session.pending)
        events=[json.loads(line) for line in session.log_path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(sum(e['event']=='user_message' for e in events),1)
        self.assertEqual(sum(e['event']=='error' for e in events),1)
        request=next(e for e in events if e['event']=='generation_request')
        self.assertEqual(request['cluster_interpretation']['label_for_humans_only'],'Interpretation 15')
        self.assertEqual(request['representative_responses'],representatives)
        system_prompt=self.generator.calls[-1][0]['content']
        self.assertIn('Interpretation 15',system_prompt)
        for response in representatives:
            self.assertIn(response,system_prompt)

    def test_duplicate_send_and_clear_blocked_while_busy(self):
        stream=self.service.stream(self.token,'once')
        next(stream)
        with self.assertRaises(ValueError): next(self.service.stream(self.token,'duplicate'))
        with self.assertRaises(ValueError): self.service.clear(self.token)
        list(stream)
        self.assertEqual(self.service._entry(self.token).session.history[0]['content'],'once')

    def test_safe_inspector_and_original_values(self):
        decision=self.pipeline.infer_policy([dict(role='user',text='x')])
        selected,reactions,ranking=policy_panels(decision,self.pipeline.metadata)
        prediction=decision['selected_reaction_prediction']
        self.assertIn(f"{prediction['expansion']:+.4f}",reactions)
        for p in [prediction['question_probability'],prediction['termination_probability'],
                  *prediction['engagement_probabilities'],*prediction['valence_probabilities']]:
            self.assertIn(f'{p*100:.2f}%',reactions)
        self.assertIn(f"{decision['selected_reward']:.6f}",selected)
        self.assertIn(f"Cluster {decision['selected_action_id']:02d}",selected)
        self.assertIn('Rank 1 / 16',selected)
        self.assertNotIn('Cluster Interpretation',selected)
        self.assertNotIn('class="interpretation"',selected)
        self.assertNotIn('Interpretation '+str(decision['selected_action_id']),selected)
        self.assertEqual(reactions.count('role="progressbar"'),8)
        self.assertNotIn('contributions',ranking)
        for action in decision['ranked_actions'][1:5]:
            self.assertIn(f"#{action['rank']}",ranking)
            self.assertIn(f"{action['reward']:.6f}",ranking)
        metadata=dict(self.pipeline.metadata)
        metadata[decision['selected_action_id']]=dict(label_for_humans_only='<script>untrusted</script>')
        self.assertEqual((selected,reactions,ranking),policy_panels(decision,metadata))

    def test_exit_has_no_fake_assistant(self):
        result=list(self.service.stream(self.token,'/exit'))[-1]
        self.assertEqual(result['history'],[])
        self.assertTrue(result['closed'])
        self.assertEqual(len(self.generator.calls),0)

    def test_gradio_config_does_not_deepcopy_loaded_models(self):
        from copy import deepcopy
        from dashboard.app import create_app
        class CopyGuardPipeline(FakePipeline):
            copies=0
            def __deepcopy__(self,memo):
                self.copies+=1
                raise AssertionError('The shared model must not be deep-copied')
        guarded=CopyGuardPipeline()
        service=DashboardService(guarded,self.generator,{},self.tmp.name)
        app=create_app(service)
        try:
            deepcopy(app.config)
            self.assertEqual(guarded.copies,0)
        finally:
            app.close(); service.close()


if __name__=='__main__': unittest.main()

"""Offline behavioral tests; no network calls or fabricated experiment results."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from conversation.history import (ContextConfig,build_predictor_context,predictor_turns,should_end)
from conversation.session import ConversationSession
from generator.config import GenerationConfig
from generator.cluster_prompt_builder import build_prompt,load_representatives
from generator.openai_generator import GenerationError,OpenAIGenerator
from end_to_end.conversation_runner import ConversationRunner

ROOT=Path(__file__).resolve().parents[2]


class FakePipeline:
    metadata={i:dict(action_id=i,cluster_id=i,label_for_humans_only=f'cluster {i}',reward='must never enter prompt') for i in range(16)}
    def __init__(self): self.seen=[]
    def infer_policy(self,turns):
        self.seen.append(turns)
        return dict(selected_action_id=2,action_mode='raw',selected_reward=.123456789,
                    selected_reaction_prediction={'expansion':.987654321},
                    selected_reward_components={'contributions':{'valence':.111111111}})


class FakeGenerator:
    config=GenerationConfig()
    def __init__(self): self.calls=[]; self.fail=False
    def generate_response(self,messages):
        self.calls.append(messages)
        if self.fail: raise GenerationError('Mock failure')
        return '테스트용 응답입니다.'


class HistoryTests(unittest.TestCase):
    def test_first_and_three_messages(self):
        history=[{'role':'user','content':'First'}]
        self.assertEqual(build_predictor_context(history),'user: First')
        history += [{'role':'assistant','content':'Reply'},{'role':'user','content':'Next'}]
        self.assertEqual(build_predictor_context(history),'user: First\nagent: Reply\nuser: Next')

    def test_window_preserves_full_history_and_roles(self):
        history=[dict(role='user' if i%2==0 else 'assistant',content=str(i)) for i in range(9)]
        result=predictor_turns(history)
        self.assertEqual(len(history),9)
        self.assertEqual(len(result),6)
        self.assertEqual(result[0],dict(role='agent',text='3'))
        self.assertEqual(result[-1],dict(role='user',text='8'))
        with self.assertRaises(ValueError): ContextConfig(max_utterances=8)

    def test_training_serialization_exact(self):
        # Existing training records, one short and one long per dataset where available.
        found=set()
        with (ROOT/'dataset/data/integration/reaction_dataset_normalized.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row=json.loads(line)
                if row.get('split')!='train': continue
                kind=(row['dataset'],len(row['context'])>1)
                if kind in found: continue
                history=[dict(role='assistant' if t['role']=='agent' else 'user',content=t['text']) for t in row['context']]
                expected='\n'.join(f"{t['role']}: {t['text']}" for t in row['context'])
                self.assertEqual(build_predictor_context(history),expected)
                self.assertEqual(predictor_turns(history),row['context'])
                found.add(kind)
                if len(found)==8: break
        self.assertEqual(len(found),8)

    def test_stop_is_conservative(self):
        self.assertTrue(should_end('대화를 종료할게요.'))
        self.assertTrue(should_end('/exit'))
        self.assertFalse(should_end('예전에 대화를 종료하고 싶었던 적이 있어요'))
        self.assertFalse(should_end('오늘은 좀 피곤해요'))


class PromptTests(unittest.TestCase):
    def test_actual_representatives_and_id_mapping(self):
        reps=load_representatives(ROOT/'clustering/cluster_samples/full_train384_k16_center_boundary.csv')
        with (ROOT/'clustering/cluster_samples/full_train384_k16_center_boundary.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        for i in range(16):
            self.assertEqual(len(reps[i]),3)
            allowed={r['agent_response'] for r in rows if int(r['cluster_id'])==i and r['sample_type']=='center'}
            self.assertTrue(set(reps[i])<=allowed)

    def test_current_user_once_and_no_numeric_policy_fields(self):
        h=[dict(role='user',content='unique current user')]
        result=build_prompt(h,2,FakePipeline.metadata,{2:['actual one','actual two','actual three']})
        encoded=json.dumps(result['messages'])
        self.assertEqual(encoded.count('unique current user'),1)
        for value in ('must never enter prompt','0.123456789','0.987654321','selected_reward'):
            self.assertNotIn(value,encoded)
        self.assertEqual(result['selected_action_id'],2)
        with self.assertRaises(ValueError):
            build_prompt(h,2,{2:dict(action_id=3,cluster_id=3)},{})

    def test_baseline_same_history_and_generation_parameters(self):
        h=[dict(role='user',content='a'),dict(role='assistant',content='b'),dict(role='user',content='c')]
        a=build_prompt(h)
        b=build_prompt(h,2,FakePipeline.metadata,{})
        self.assertEqual(a['messages'][1:],b['messages'][1:])
        self.assertEqual(a['messages'][0]['content'],b['messages'][0]['content'].split('\n\n参考資料')[0])
        self.assertTrue(b['representatives_missing'])
        self.assertEqual(len(build_prompt(h,max_history_messages=1)['messages']),2)


class SessionTests(unittest.TestCase):
    def test_multiturn_log_failure_retry_and_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            session=ConversationSession(tmp); pipeline=FakePipeline(); generator=FakeGenerator()
            runner=ConversationRunner(pipeline,generator,{2:['one','two','three']})
            runner.respond(session,'first')
            generator.fail=True
            with self.assertRaises(GenerationError): runner.respond(session,'second')
            self.assertEqual([v['role'] for v in session.history],['user','assistant','user'])
            self.assertEqual(len(session.turns),1)
            generator.fail=False; runner.respond(session)
            self.assertEqual([v['role'] for v in session.history],['user','assistant','user','assistant'])
            self.assertEqual([v['content'] for v in generator.calls[-1][1:]],['first','테스트용 응답입니다.','second'])
            self.assertEqual(pipeline.seen[-1][-1],dict(role='user',text='second'))
            self.assertEqual(session.turns[-1]['predictor_context'],'user: first\nagent: 테스트용 응답입니다.\nuser: second')
            self.assertEqual(session.turns[-1]['history_length'],3)
            self.assertFalse(session.add_user('/exit'))
            self.assertEqual(len(session.history),4)
            session.close()
            events=[json.loads(line) for line in session.log_path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(sum(e['event']=='user_message' for e in events),2)
            self.assertEqual(sum(e['event']=='assistant_message' for e in events),2)
            self.assertEqual(events[-1]['event'],'session_end')
            self.assertTrue({'session_start','policy_decision','generation_request','error'} <= {e['event'] for e in events})
            for event in events:
                self.assertTrue({'timestamp','turn_index','session_id'}<=event.keys())

    def test_natural_stop_is_preserved_but_no_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=ConversationSession(tmp)
            self.assertFalse(s.add_user('대화를 종료할게요.'))
            self.assertEqual(len(s.history),1)
            self.assertIsNone(s.pending)
            s.close()


class APITests(unittest.TestCase):
    def test_mock_sdk_and_sanitized_errors(self):
        calls=[]
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',message=SimpleNamespace(content='실제 API 아님'))])
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        generator=OpenAIGenerator(GenerationConfig(),client)
        self.assertEqual(generator.generate_response([dict(role='user',content='x')]),'실제 API 아님')
        self.assertEqual(calls[0]['model'],'gpt-4.1')
        self.assertEqual(calls[0]['temperature'],.5)
        self.assertEqual(calls[0]['max_completion_tokens'],512)
        def fail(**kwargs): raise RuntimeError('SECRET_API_KEY_VALUE')
        client.chat.completions.create=fail
        with self.assertRaises(GenerationError) as caught:
            generator.generate_response([])
        self.assertNotIn('SECRET_API_KEY_VALUE',str(caught.exception))

    def test_incomplete_response_not_committed(self):
        def create(**kwargs): return SimpleNamespace(choices=[SimpleNamespace(finish_reason='length')])
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with self.assertRaises(GenerationError): OpenAIGenerator(client=client).generate_response([])


if __name__=='__main__':
    unittest.main()

"""Real frozen encoder/predictor plus explicitly mocked generation (offline)."""
import tempfile
import unittest
import numpy as np

from conversation.session import ConversationSession
from conversation.history import predictor_turns,build_predictor_context
from generator.config import GenerationConfig
from end_to_end.pipeline import ReactionPipeline,sha256
from end_to_end.conversation_runner import ConversationRunner


class MockGeneration:
    config=GenerationConfig()
    def generate_response(self,messages):
        return 'Mock assistant reply for offline integration testing.'


class FrozenContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline=ReactionPipeline()

    def test_roles_are_encoded_as_text_and_affect_embedding(self):
        p=self.pipeline
        first=[dict(role='user',text='Hello'),dict(role='agent',text='Hello'),dict(role='user',text='How are you?')]
        changed=[dict(role='agent',text='Hello'),dict(role='user',text='Hello'),dict(role='user',text='How are you?')]
        a=p.encode_turns(first); b=p.encode_turns(changed)
        self.assertEqual(a.shape,(1,384))
        self.assertEqual(a.dtype,np.float32)
        self.assertFalse(np.array_equal(a,b))
        self.assertTrue(np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-6))
        self.assertFalse(any(v.requires_grad for v in p.model.parameters()))
        self.assertFalse(any(v.requires_grad for v in p.encoder.parameters()))
        self.assertEqual(p.epoch,9)
        self.assertEqual(sha256(p.checkpoint_path),'3dae77f2e017822a86886888c79ca4d0a8d1b487092e9622461c00f5641d3fed')

    def test_real_predictor_multiturn_mock_generation_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            session=ConversationSession(tmp)
            runner=ConversationRunner(self.pipeline,MockGeneration(),{})
            for i in range(4):
                result=runner.respond(session,f'This is user message {i}.')
                self.assertEqual(result['context']['context_window_size'],min(2*i+1,6))
                self.assertEqual(result['context']['history_length'],2*i+1)
                self.assertEqual(len(session.history),2*i+2)
            self.assertEqual(session.turns[-1]['context_window_size'],6)
            # Context is taken before the just-generated assistant is appended.
            expected_history=session.history[:-1]
            self.assertEqual(session.turns[-1]['predictor_context'],build_predictor_context(expected_history))
            self.assertEqual(predictor_turns(expected_history)[0]['role'],'agent')
            session.close()


if __name__=='__main__': unittest.main()

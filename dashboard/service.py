"""Session-isolated streaming adapter; the existing ConversationRunner runs exactly once."""
from copy import deepcopy
from dataclasses import dataclass,field
from queue import Queue
from threading import Event,Lock,RLock,Thread
from uuid import uuid4
import logging

from conversation.session import ConversationSession
from end_to_end.conversation_runner import ConversationRunner
from generator.openai_generator import GenerationError
from .views import EMPTY_SELECTED,EMPTY_REACTIONS,EMPTY_RANKING,policy_panels

LOG=logging.getLogger(__name__)


@dataclass
class BrowserSession:
    session: ConversationSession
    lock: object=field(default_factory=Lock)


class DashboardService:
    def __init__(self,pipeline,generator,representatives,log_dir='logs/conversations'):
        self.pipeline=pipeline
        self.runner=ConversationRunner(pipeline,generator,representatives)
        self.log_dir=log_dir
        self._sessions={}; self._registry_lock=RLock(); self._model_lock=Lock()

    @staticmethod
    def new_token(): return str(uuid4())

    def _entry(self,token):
        if not isinstance(token,str) or not token:
            raise ValueError('Missing browser Session State')
        with self._registry_lock:
            if token not in self._sessions:
                self._sessions[token]=BrowserSession(ConversationSession(self.log_dir))
            return self._sessions[token]

    @staticmethod
    def snapshot(session=None,panels=None,status='Ready · 새 메시지를 입력하세요.',busy=False,retry=False):
        selected,reactions,ranking=panels or (EMPTY_SELECTED,EMPTY_REACTIONS,EMPTY_RANKING)
        return dict(history=deepcopy(session.history) if session else [],selected=selected,reactions=reactions,
                    ranking=ranking,status=status,busy=busy,retry=retry,
                    closed=session is not None and session.status=='closed')

    def stream(self,token,text='',retry=False):
        entry=self._entry(token); session=entry.session
        if not entry.lock.acquire(blocking=False):
            raise ValueError('이미 처리 중인 턴이 있습니다. 완료 후 다시 시도하세요.')
        worker=None; policy_displayed=Event()
        try:
            if session.status=='closed':
                yield self.snapshot(session,status='종료된 대화입니다. Clear Conversation으로 새로 시작하세요.'); return
            if retry:
                if session.pending is None:
                    yield self.snapshot(session,status='재시도할 실패 턴이 없습니다.'); return
            else:
                if session.pending is not None:
                    yield self.snapshot(session,status='실패한 User 턴이 보존되어 있습니다. Retry 또는 Clear를 선택하세요.',retry=True); return
                if not isinstance(text,str) or not text.strip():
                    yield self.snapshot(session,status='메시지를 입력해 주세요.'); return
                if not session.add_user(text):
                    session.close('user_exit')
                    yield self.snapshot(session,status='대화를 종료했습니다. Clear Conversation으로 새 대화를 시작하세요.'); return
            # The actual session has already received the User, just as in CLI.
            yield self.snapshot(session,status='문맥 인코딩 · 16개 Action 평가 중…',busy=True)
            events=Queue()
            def observe(decision,context):
                events.put(('policy',(deepcopy(decision),deepcopy(context))))
                policy_displayed.wait()
            def run():
                try:
                    # Shared Keras/Torch models are never used concurrently.
                    with self._model_lock:
                        result=self.runner.respond(session,on_policy=observe)
                    events.put(('done',result))
                except Exception as exc:
                    LOG.error('Dashboard turn failed (%s)',type(exc).__name__)
                    message=str(exc) if isinstance(exc,GenerationError) else f'추론 처리 중 오류가 발생했습니다 ({type(exc).__name__}).'
                    events.put(('error',message))
            worker=Thread(target=run,name='e2e-dashboard-turn',daemon=True)
            worker.start(); panels=None
            while True:
                kind,payload=events.get()
                if kind=='policy':
                    decision,context=payload
                    panels=policy_panels(decision,self.pipeline.metadata)
                    yield self.snapshot(session,panels,
                                        f"Action 선택 완료 · {context['context_window_size']}발화 Context · LLM 응답 생성 중…",busy=True)
                    policy_displayed.set()
                elif kind=='done':
                    yield self.snapshot(session,panels,'응답 생성 완료 · 다음 메시지를 입력하세요.'); break
                else:
                    yield self.snapshot(session,panels,'응답 실패 · '+payload,retry=session.pending is not None); break
        finally:
            policy_displayed.set()
            if worker is not None: worker.join()
            entry.lock.release()

    def release(self,token):
        with self._registry_lock:
            entry=self._sessions.get(token)
        if entry is None: return
        with entry.lock:
            entry.session.close('browser_session_released')
            with self._registry_lock:
                self._sessions.pop(token,None)

    def clear(self,token):
        with self._registry_lock: entry=self._sessions.get(token)
        if entry is not None and entry.lock.locked():
            raise ValueError('처리 중에는 Clear를 실행할 수 없습니다. 완료 후 다시 시도하세요.')
        self.release(token)
        return self.new_token(),self.snapshot(status='대화를 초기화했습니다. 새 메시지를 입력하세요.')

    def close(self):
        with self._registry_lock: tokens=list(self._sessions)
        for token in tokens: self.release(token)

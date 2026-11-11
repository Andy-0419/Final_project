"""Actual conversation state and local, append-only JSONL audit events."""
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4
from .history import should_end


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class ConversationSession:
    def __init__(self, log_dir='logs/conversations'):
        self.session_id=str(uuid4())
        self.created_at=timestamp()
        self.history=[]; self.turns=[]; self.status='active'; self.pending=None
        directory=Path(log_dir)
        if not directory.is_absolute():
            directory=Path(__file__).resolve().parents[1]/directory
        directory.mkdir(parents=True,exist_ok=True)
        self.log_path=directory/f"session_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{self.session_id}.jsonl"
        self._stream=self.log_path.open('x',encoding='utf-8')
        self.emit('session_start',created_at=self.created_at)

    def emit(self,event,**details):
        row=dict(event=event,session_id=self.session_id,timestamp=timestamp(),
                 turn_index=len(self.turns),**details)
        self._stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        self._stream.flush()

    def add_user(self,text):
        if self.status!='active': raise ValueError('Session is closed')
        if not isinstance(text,str) or not text.strip(): raise ValueError('User input must be nonempty')
        if should_end(text):
            if text.strip().lower() not in ('/exit','/quit'):
                self.history.append({'role':'user','content':text})
                self.emit('user_message',content=text,history_length=len(self.history),termination_control=True)
            return False
        if self.pending is not None: raise ValueError('A turn is pending; retry it before adding another user message')
        self.history.append({'role':'user','content':text})
        self.pending={'user_input':text,'turn_index':len(self.turns),'timestamp':timestamp()}
        self.emit('user_message',content=text,history_length=len(self.history))
        return True

    def commit_assistant(self,text,metadata):
        if self.pending is None: raise ValueError('No pending user turn')
        if not isinstance(text,str) or not text.strip(): raise ValueError('Empty assistant message')
        record={**self.pending,**metadata,'generated_response':text}
        self.history.append({'role':'assistant','content':text})
        self.emit('assistant_message',content=text,history_length=len(self.history),turn=record)
        self.turns.append(record); self.pending=None

    def close(self,reason='user_exit'):
        if self.status=='closed': return
        self.emit('session_end',reason=reason,history=self.history,turns=self.turns,
                  pending_user_turn=self.pending,status='closed')
        self.status='closed'; self._stream.close()

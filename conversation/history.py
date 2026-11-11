"""Pure history adaptation, matching the existing training context contract."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ContextConfig:
    # integrate_dataset.py and all four parsers: six utterances, not six pairs.
    max_utterances: int = 6
    context_format: str = 'user/agent: text; newline-separated (predictor.embedding_extractor.context_text)'
    max_tokens: int = 256

    def __post_init__(self):
        if self.max_utterances!=6 or self.max_tokens!=256:
            raise ValueError('Only the audited training window=6 / encoder max_length=256 is supported')


def validated_history(history):
    result=[]
    for item in history:
        if item.get('role') not in ('user','assistant') or not isinstance(item.get('content'),str) or not item['content'].strip():
            raise ValueError('History requires real nonempty user/assistant content')
        result.append({'role':item['role'],'content':item['content']})
    if not result or result[-1]['role']!='user':
        raise ValueError('Predictor/LLM history must end with the current user message')
    return result


def predictor_turns(history, context_config=None):
    config=context_config or ContextConfig()
    values=validated_history(history)[-config.max_utterances:]
    return [{'role':'agent' if v['role']=='assistant' else 'user','text':v['content']} for v in values]


def build_predictor_context(history, context_config=None):
    """Exact training serialization; no added wrapping, cleaning or instructions.

    Source-specific cleaning happened in dataset parsers; the Encoder itself
    preserves text and role order. Do not impose ESConv cleaning on other data.
    """
    return '\n'.join(f"{turn['role']}: {turn['text']}" for turn in predictor_turns(history,context_config))


def llm_history(history, max_messages=None):
    values=validated_history(history)
    if max_messages is not None:
        if type(max_messages) is not int or max_messages<1:
            raise ValueError('LLM history limit must be a positive message count or None')
        values=values[-max_messages:]
    return values


def should_end(text):
    """Conservative whole-message matches; no substring or inferred intent."""
    value=text.strip().lower().rstrip('.!。！')
    return value in {'/exit','/quit','대화 그만할게요','대화를 그만할게요','대화 그만하겠습니다',
                     '대화를 종료할게요','대화를 종료하겠습니다','오늘 대화는 여기까지 할게요',
                     'i want to end this conversation','end this conversation',
                     "let's end this conversation",'stop this conversation'}

"""ESConv interaction extraction including genuinely terminal supporter turns.

Keep this separate from the original interaction_dataset.py baseline.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def clean_text(value: Any) -> str:
    return ' '.join(str(value or '').split())


@dataclass
class TerminationInteraction:
    dataset: str
    conv_id: str
    turn_id: int
    context: list[dict[str, str]]
    user_utterance: str
    agent_response: str
    next_user_utterance: str | None
    strategy: str | None = None
    feedback: float | None = None
    split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_esconv_termination_interactions(
    json_path: str | Path,
    max_context_turns: int | None = 6,
) -> list[TerminationInteraction]:
    """Strict seeker-supporter-seeker, plus final seeker-supporter at dialogue end.

    A supporter followed by another supporter is *not* labeled termination.
    The last turn of a truncated recording is only an observed endpoint, not
    necessarily evidence of voluntary disengagement.
    """
    with Path(json_path).open(encoding='utf-8') as f:
        conversations = json.load(f)
    samples: list[TerminationInteraction] = []
    for conv_idx, conv in enumerate(conversations):
        dialog = conv.get('dialog', [])
        conv_id = str(conv.get('conv_id', conv.get('id', f'esconv_{conv_idx}')))
        metadata = {key: conv.get(key) for key in (
            'experience_type', 'emotion_type', 'problem_type', 'situation',
            'survey_score',
        )}
        for i in range(1, len(dialog)):
            current, previous = dialog[i], dialog[i - 1]
            if current.get('speaker') != 'supporter' or previous.get('speaker') != 'seeker':
                continue
            terminal = i == len(dialog) - 1
            if not terminal and dialog[i + 1].get('speaker') != 'seeker':
                continue
            user = clean_text(previous.get('content'))
            response = clean_text(current.get('content'))
            next_user = None if terminal else clean_text(dialog[i + 1].get('content'))
            if not user or not response or (not terminal and not next_user):
                continue
            start = 0 if max_context_turns is None else max(0, i - max_context_turns)
            context = [
                {'role': 'user' if turn['speaker'] == 'seeker' else 'agent',
                 'text': clean_text(turn.get('content'))}
                for turn in dialog[start:i]
                if turn.get('speaker') in ('seeker', 'supporter') and clean_text(turn.get('content'))
            ]
            annotation = current.get('annotation') or {}
            next_annotation = {} if terminal else (dialog[i + 1].get('annotation') or {})
            feedback = next_annotation.get('feedback')
            try:
                feedback = float(feedback) if feedback not in (None, '') else None
            except (ValueError, TypeError):
                feedback = None
            samples.append(TerminationInteraction(
                dataset='esconv', conv_id=conv_id, turn_id=i,
                context=context, user_utterance=user, agent_response=response,
                next_user_utterance=next_user, strategy=annotation.get('strategy'),
                feedback=feedback, metadata={**metadata, 'observed_terminal': terminal},
            ))
    return samples

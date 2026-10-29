"""EmoWOZ multiwoz/dialmage -> common reaction interaction records.

Preserves source splits and human valence annotations; no model inference here.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterator
from dataset.reaction.integration_schema import InteractionRecord

VALENCE_ID = {0: 1, 1: 0, 2: 0, 3: 0, 4: 0, 5: 2, 6: 2}


def _text(turn: dict) -> str:
    value = turn.get('text')
    if not isinstance(value, str):
        raise ValueError(f'Missing/non-string turn text: {turn!r}')
    return value


def parse_emowoz(input_dir: str | Path) -> Iterator[InteractionRecord]:
    root = Path(input_dir)
    multi = json.loads((root / 'emowoz-multiwoz.json').read_text(encoding='utf-8'))
    dialmage = json.loads((root / 'emowoz-dialmage.json').read_text(encoding='utf-8'))
    splits = json.loads((root / 'data-split.json').read_text(encoding='utf-8'))
    seen: set[tuple[str, str]] = set()
    for split in ('train', 'dev', 'test'):
        for source, data in (('multiwoz', multi), ('dialmage', dialmage)):
            for did in dict.fromkeys(splits[split][source]):
                key = (source, str(did))
                if key in seen:
                    raise ValueError(f'Cross-split duplicate dialogue: {key}')
                seen.add(key)
                if did not in data:
                    raise KeyError(f'Missing dialogue: {key}')
                log = data[did]['log']
                for i in range(2, len(log), 2):
                    # The source format alternates user/system turns. Require an
                    # observed intervening system turn; never invent termination.
                    prev_user = _text(log[i - 2])
                    agent = _text(log[i - 1])
                    next_user = _text(log[i])
                    raw = log[i].get('emotion')
                    if not isinstance(raw, list) or len(raw) < 4 or not isinstance(raw[3], dict):
                        raise ValueError(f'Unexpected annotation: {key} turn={i}: {raw!r}')
                    emotion_id = raw[3].get('emotion')
                    if type(emotion_id) is not int or emotion_id not in VALENCE_ID:
                        raise ValueError(f'Invalid emotion: {key} turn={i}: {emotion_id!r}')
                    if not prev_user.strip() or not agent.strip() or not next_user.strip():
                        continue
                    yield {
                        'dataset': 'emowoz', 'source_dataset': source,
                        'conv_id': str(did), 'turn_id': str(i), 'split': split,
                        'current_user': prev_user, 'agent_response': agent,
                        'next_user': next_user, 'context': [
                            {'role': 'user' if j % 2 == 0 else 'agent', 'text': _text(log[j])}
                            for j in range(max(0, i - 1 - 6), i - 1)
                            if _text(log[j]).strip()
                        ],
                        'strategy': None, 'feedback': None,
                        'human_valence': VALENCE_ID[emotion_id],
                        'metadata': {'emotion_label': emotion_id},
                    }

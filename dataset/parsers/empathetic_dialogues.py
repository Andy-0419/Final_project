"""Parse official EmpatheticDialogues train/valid/test CSV into InteractionRecord.

Only observed user-agent-next_user triples are emitted; no artificial terminal
labels are generated. The first speaker of each conversation is the user.
"""
from __future__ import annotations

import csv
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from dataset.reaction.integration_schema import InteractionRecord

FILES = {'train': 'train.csv', 'val': 'valid.csv', 'test': 'test.csv'}
REQUIRED = {'conv_id', 'utterance_idx', 'context', 'prompt', 'speaker_idx', 'utterance'}


def _find_dir(path: str | Path) -> Path:
    root = Path(path)
    if root.is_file():
        raise ValueError('Pass the directory containing train.csv/valid.csv/test.csv')
    if all((root / name).is_file() for name in FILES.values()):
        return root
    nested = root / 'empatheticdialogues'
    if all((nested / name).is_file() for name in FILES.values()):
        return nested
    raise FileNotFoundError(f'Cannot find official EmpatheticDialogues CSV files under {root}')


def _normalize(text: str) -> str:
    # Official dataset encodes commas as the literal token _comma_.
    return text.replace('_comma_', ',').strip()


def parse_empathetic_dialogues(
    input_dir: str | Path,
    max_context_turns: int | None = 6,
) -> Iterator[InteractionRecord]:
    if max_context_turns is not None and max_context_turns < 1:
        raise ValueError('max_context_turns must be positive or None')
    root = _find_dir(input_dir)
    global_convs: set[str] = set()
    for split, filename in FILES.items():
        conversations: dict[str, list[dict[str, str]]] = defaultdict(list)
        with (root / filename).open('r', encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, restkey='_extra_fields')
            if not REQUIRED.issubset(reader.fieldnames or []):
                raise ValueError(f'{filename}: missing columns {REQUIRED - set(reader.fieldnames or [])}')
            for line_no, row in enumerate(reader, 2):
                if not row.get('conv_id') or not row.get('utterance_idx'):
                    raise ValueError(f'{filename}:{line_no}: missing conversation/turn identifier')
                # Some official CSV rows have an extra trailing field. The required
                # columns are intact; discard that field, not the whole row.
                row.pop('_extra_fields', None)
                conversations[row['conv_id']].append(row)
        for conv_id, rows in conversations.items():
            if conv_id in global_convs:
                raise ValueError(f'Conversation ID occurs across splits: {conv_id}')
            global_convs.add(conv_id)
            try:
                rows.sort(key=lambda r: int(r['utterance_idx']))
                indices = [int(r['utterance_idx']) for r in rows]
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Non-integer utterance_idx in {split}/{conv_id}') from exc
            if len(set(indices)) != len(indices):
                raise ValueError(f'Duplicate utterance_idx in {split}/{conv_id}')
            if not rows or indices[0] != 1:
                warnings.warn(f'Skipping {split}/{conv_id}: first utterance_idx={indices[0] if indices else None}, expected 1', stacklevel=2)
                continue
            if indices != list(range(1, len(rows) + 1)):
                warnings.warn(f'Skipping {split}/{conv_id}: nonconsecutive utterance indices {indices}', stacklevel=2)
                continue
            first_speaker = rows[0]['speaker_idx']
            if not first_speaker:
                raise ValueError(f'Missing first speaker in {split}/{conv_id}')
            speakers = {r['speaker_idx'] for r in rows}
            if len(speakers) != 2:
                # A one-turn dialogue cannot provide a triple; do not invent data.
                if len(rows) == 1:
                    continue
                warnings.warn(f'Skipping {split}/{conv_id}: expected two speakers, got {speakers}', stacklevel=2)
                continue
            other_speaker = next(s for s in speakers if s != first_speaker)
            if any(r['speaker_idx'] != (first_speaker if pos % 2 == 0 else other_speaker) for pos, r in enumerate(rows)):
                warnings.warn(f'Skipping {split}/{conv_id}: nonalternating speakers', stacklevel=2)
                continue
            if any(not isinstance(r.get('utterance'), str) or not r['utterance'].strip() for r in rows):
                warnings.warn(f'Skipping {split}/{conv_id}: empty utterance', stacklevel=2)
                continue
            turns = []
            for pos, r in enumerate(rows):
                expected = first_speaker if pos % 2 == 0 else other_speaker
                if r['speaker_idx'] != expected:
                    raise ValueError(f'Nonalternating speakers in {split}/{conv_id}, utterance_idx={indices[pos]}')
                value = r.get('utterance')
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f'Empty utterance in {split}/{conv_id}, utterance_idx={indices[pos]}')
                turns.append({'role': 'user' if pos % 2 == 0 else 'agent', 'text': _normalize(value)})
            # User at 0,2,4...; agent at 1,3,5...; next user at 2,4,6...
            for agent_pos in range(1, len(turns) - 1, 2):
                prior = turns[:agent_pos]  # ends at current user
                context = prior[-max_context_turns:] if max_context_turns is not None else prior
                yield {
                    'dataset': 'empathetic_dialogues',
                    'source_dataset': 'empathetic_dialogues',
                    'conv_id': conv_id,
                    'turn_id': str(indices[agent_pos]),
                    'split': split,
                    'context': context,
                    'current_user': turns[agent_pos - 1]['text'],
                    'agent_response': turns[agent_pos]['text'],
                    'next_user': turns[agent_pos + 1]['text'],
                    'strategy': None,
                    'feedback': None,
                    'metadata': {
                        'emotion_context': rows[0].get('context'),
                        'prompt': _normalize(rows[0].get('prompt') or ''),
                        'selfeval': rows[0].get('selfeval'),
                        'tags': rows[0].get('tags'),
                        'speaker_user': first_speaker,
                        'speaker_agent': other_speaker,
                        'next_user_utterance_idx': indices[agent_pos + 1],
                    },
                }

"""Append ESConv/Failed-ESConv/EmoWOZ/EmpatheticDialogues reactions to one dataset/data/integration/reaction_dataset.jsonl.

Run from project root: python -m dataset.reaction.integrate_dataset --dataset esconv --input PATH
Use --dataset emowoz --input DIR for EmoWOZ. The output path is overridable.
New rows use canonical train/val/test names (dev/validation -> val), retaining
metadata.original_split when renamed. Existing rows are skipped by sample key;
use dataset.check.normalize_reaction_splits to migrate an existing JSONL without
recomputing labels or reversing previous cleaning/split assignments.
"""
from __future__ import annotations
import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any
from dataset.reaction.integration_schema import InteractionRecord, IntegratedReactionRecord
from dataset.reaction.split_policy import normalize_record_split

from dataset.parsers.esconv import parse_esconv
from dataset.parsers.failed_esconv import parse_failed_esconv
from dataset.parsers.emowoz import parse_emowoz
from dataset.parsers.empathetic_dialogues import parse_empathetic_dialogues
from dataset.reaction.reaction_analyzer import ReactionAnalyzer

DEFAULT_OUTPUT = Path('dataset/data/integration/reaction_dataset.jsonl')


def _key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (str(row['dataset']), str(row.get('source_dataset') or row['dataset']),
            str(row['conv_id']), str(row['turn_id']))


def _existing_keys(path: Path) -> set[tuple[str, str, str, str]]:
    keys = set()
    if not path.exists():
        return keys
    with path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = _key(row)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'Invalid existing JSONL at {path}:{line_no}') from exc
            if key in keys:
                raise ValueError(f'Duplicate key already present in {path}:{line_no}: {key}')
            keys.add(key)
    return keys


def _validate_interaction(item: InteractionRecord) -> None:
    required = ('dataset', 'source_dataset', 'conv_id', 'turn_id', 'split',
                'context', 'current_user', 'agent_response', 'next_user',
                'strategy', 'feedback', 'metadata')
    missing = [name for name in required if name not in item]
    if missing:
        raise ValueError(f'Missing interaction fields: {missing}')
    if not isinstance(item['current_user'], str) or not item['current_user'].strip():
        raise ValueError('current_user must be nonempty')
    if not isinstance(item['agent_response'], str) or not item['agent_response'].strip():
        raise ValueError('agent_response must be nonempty')
    if item['next_user'] is not None and not isinstance(item['next_user'], str):
        raise ValueError('next_user must be str or None')
    context = item['context']
    if not isinstance(context, list) or not context:
        raise ValueError('context must be a nonempty list of role/text turns')
    for turn in context:
        if not isinstance(turn, dict) or turn.get('role') not in ('user', 'agent') or not isinstance(turn.get('text'), str):
            raise ValueError(f'Invalid context turn: {turn!r}')
    if context[-1] != {'role': 'user', 'text': item['current_user']}:
        raise ValueError('context must end with the current_user turn')
    if not isinstance(item['metadata'], dict):
        raise ValueError('metadata must be dict')


def _validate_integrated(row: IntegratedReactionRecord) -> None:
    if [target['name'] for target in row['targets']] != ReactionAnalyzer.TARGET_ORDER:
        raise ValueError('Reaction target order mismatch')


def integrate_dataset(dataset: str, input_path: str | Path,
                      output_path: str | Path = DEFAULT_OUTPUT,
                      valence_checkpoint: str | Path | None = None,
                      engagement_checkpoint: str | Path | None = None,
                      device: str | None = None,
                      max_context_turns: int | None = 6,
                      use_human_valence: bool = True) -> dict[str, Any]:
    """Append only unseen samples. One analyzer instance is reused across rows.

    Writes via append; validates every record before writing. A failed run may
    leave a valid prefix, and rerunning safely skips previously written keys.
    """
    if dataset == 'esconv':
        records = parse_esconv(input_path, max_context_turns=max_context_turns)
    elif dataset == 'failed_esconv':
        records = parse_failed_esconv(input_path, max_context_turns=max_context_turns)
    elif dataset == 'emowoz':
        records = parse_emowoz(input_path)
    elif dataset == 'empathetic_dialogues':
        records = parse_empathetic_dialogues(input_path, max_context_turns=max_context_turns)
    else:
        raise ValueError(f'Unsupported dataset: {dataset}')
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = _existing_keys(output)
    analyzer = ReactionAnalyzer.from_checkpoints(
        valence_checkpoint=valence_checkpoint,
        engagement_checkpoint=engagement_checkpoint,
        device=device,
    )
    counts: Counter[str] = Counter()
    with output.open('a', encoding='utf-8') as f:
        for item in records:
            key = _key(item)
            if key in seen:
                counts['skipped_existing'] += 1
                continue
            if not isinstance(item.get('current_user'), str) or not isinstance(item.get('agent_response'), str):
                raise ValueError(f'Invalid interaction: {key}')
            _validate_interaction(item)
            row = analyzer.build_sample(
                dataset=item['dataset'], conv_id=item['conv_id'], turn_id=item['turn_id'],
                current_user=item['current_user'], next_user=item['next_user'],
            )
            # Human annotations take priority over model predictions when available.
            if use_human_valence and item.get('human_valence') is not None:
                target = next(t for t in row['targets'] if t['name'] == 'valence')
                target.update(value=int(item['human_valence']), mask=True,
                              source='human_annotation', confidence=None)
            row.update({
                'source_dataset': item.get('source_dataset', dataset),
                'split': item.get('split'),
                'current_user': item['current_user'],
                'agent_response': item['agent_response'],
                'next_user': item['next_user'],
                'context': item.get('context'),
                'strategy': item.get('strategy'),
                'feedback': item.get('feedback'),
                'metadata': item.get('metadata') or {},
            })
            row = normalize_record_split(row)
            _validate_integrated(row)
            # Flush every row so interrupted runs are resumable.
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()
            seen.add(key)
            counts['added'] += 1
            counts['terminal'] += int(item['next_user'] is None)
            for t in row['targets']:
                if t['mask']:
                    counts[f"available_{t['name']}"] += 1
    return {'dataset': dataset, 'output': str(output), 'existing_total_after': len(seen), **counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['esconv', 'failed_esconv', 'emowoz', 'empathetic_dialogues'], required=True)
    parser.add_argument('--input', required=True, help='Raw ESConv/Failed-ESConv JSON file or EmoWOZ/EmpatheticDialogues directory')
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--valence-checkpoint', default=None)
    parser.add_argument('--engagement-checkpoint', default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--max-context-turns', type=int, default=6)
    parser.add_argument('--disable-human-valence', action='store_true')
    args = parser.parse_args()
    result = integrate_dataset(
        dataset=args.dataset, input_path=args.input, output_path=args.output,
        valence_checkpoint=args.valence_checkpoint,
        engagement_checkpoint=args.engagement_checkpoint,
        device=args.device, max_context_turns=args.max_context_turns,
        use_human_valence=not args.disable_human_valence,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

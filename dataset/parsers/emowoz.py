"""Build EmoWOZ reaction targets and a human-labeled valence training JSONL.

Run: python -m dataset.parsers.emowoz --input-dir dataset/data/raw/emowoz
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from dataset.reaction.reaction_analyzer import ReactionAnalyzer

VALENCE_ID = {0: 1, 1: 0, 2: 0, 3: 0, 4: 0, 5: 2, 6: 2}


def _text(turn: dict) -> str:
    value = turn.get('text')
    if not isinstance(value, str):
        raise ValueError(f'Missing/non-string turn text: {turn!r}')
    return value


def build_emowoz(input_dir: str | Path, output_dir: str | Path) -> dict:
    root, dest = Path(input_dir), Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    multi = json.loads((root / 'emowoz-multiwoz.json').read_text(encoding='utf-8'))
    dialmage = json.loads((root / 'emowoz-dialmage.json').read_text(encoding='utf-8'))
    splits = json.loads((root / 'data-split.json').read_text(encoding='utf-8'))
    if set(multi) & set(dialmage):
        raise ValueError('Overlapping dialogue IDs across source datasets')
    analyzer = ReactionAnalyzer()
    stats = {}
    seen = set()
    for split in ('train', 'dev', 'test'):
        counts = Counter()
        reaction_path = dest / f'emowoz_reactions_{split}.jsonl'
        valence_path = dest / f'emowoz_valence_{split}.jsonl'
        with reaction_path.open('w', encoding='utf-8') as reactions, valence_path.open('w', encoding='utf-8') as labels:
            for source, data in (('multiwoz', multi), ('dialmage', dialmage)):
                for did in dict.fromkeys(splits[split][source]):
                    key = (source, did)
                    if key in seen:
                        raise ValueError(f'Cross-split duplicate dialogue: {key}')
                    seen.add(key)
                    if did not in data:
                        raise KeyError(f'Missing dialogue: {key}')
                    log = data[did]['log']
                    counts['dialogues'] += 1
                    for i in range(0, len(log), 2):
                        turn = log[i]
                        utterance = _text(turn)
                        raw = turn.get('emotion')
                        if not isinstance(raw, list) or len(raw) < 4 or not isinstance(raw[3], dict):
                            raise ValueError(f'Unexpected annotation: {key} turn={i}: {raw!r}')
                        emotion_id = raw[3].get('emotion')
                        if type(emotion_id) is not int or emotion_id not in VALENCE_ID:
                            raise ValueError(f'Invalid emotion: {key} turn={i}: {emotion_id!r}')
                        valence_id = VALENCE_ID[emotion_id]
                        # Every user turn has a human emotion label, including the first.
                        labels.write(json.dumps({
                            'dataset': 'emowoz', 'source_dataset': source, 'conv_id': str(did),
                            'turn_id': str(i), 'split': split, 'utterance': utterance,
                            'emotion_label': emotion_id, 'valence_label': valence_id,
                            'label_source': 'human_annotation',
                        }, ensure_ascii=False) + '\n')
                        counts['valence_rows'] += 1
                        counts[f'valence_{valence_id}'] += 1
                        # Reaction y for user_i needs previous user_(i-2) and the intervening system turn.
                        # First user turn is not a reaction to an observed system turn.
                        if i == 0:
                            continue
                        previous_user = _text(log[i - 2])
                        row = analyzer.build_sample(
                            dataset='emowoz', conv_id=str(did), turn_id=i,
                            current_user=previous_user, next_user=utterance,
                        )
                        # Human label overrides the unavailable learned valence placeholder.
                        valence_feature = next(x for x in row['targets'] if x['name'] == 'valence')
                        valence_feature.update(value=valence_id, mask=True,
                                               source='human_annotation', confidence=None)
                        # Preserve source and split for unambiguous joins and leakage checks.
                        row['source_dataset'] = source
                        row['split'] = split
                        row['emotion_label'] = emotion_id
                        reactions.write(json.dumps(row, ensure_ascii=False) + '\n')
                        counts['reaction_rows'] += 1
        stats[split] = dict(counts)
    (dest / 'emowoz_parser_stats.json').write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', default='dataset/data/raw/emowoz')
    parser.add_argument('--output-dir', default='dataset/data/reactions/emowoz')
    args = parser.parse_args()
    print(json.dumps(build_emowoz(args.input_dir, args.output_dir), indent=2))


if __name__ == '__main__':
    main()

"""Create and independently verify a normalized copy, without label inference.

python -m dataset.check.normalize_reaction_splits
Existing destinations and in-place conversion are refused. Integration's append
deduplication does not migrate existing rows; use this tool for an existing file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from dataset.check.check_reaction_dataset import load_split_map
from dataset.reaction.split_policy import normalize_record_split, normalize_split

ROOT = Path('dataset/data/integration')


def _rows(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_normalized_dataset(before_path, after_path, emowoz_splits=None):
    """Compare keys, split membership, all fields, targets and conversations.

    Verification deliberately compares fields rather than calling the record
    transformation again. Noncanonical dev outside EmoWOZ is rejected here.
    """
    source_map = load_split_map(Path(emowoz_splits)) if emowoz_splits else None
    keys = [set(), set()]
    split_keys = [defaultdict(set), defaultdict(set)]
    distributions = [Counter(), Counter()]
    conversations = [defaultdict(set), defaultdict(set)]
    moved = set()
    changed = 0
    for index, pair in enumerate(zip_longest(_rows(before_path), _rows(after_path)), 1):
        before, after = pair
        if before is None or after is None:
            raise ValueError('Record counts differ')
        for side, row in enumerate(pair):
            key = tuple(str(row[k]) for k in ('dataset', 'source_dataset', 'conv_id', 'turn_id'))
            if key in keys[side]:
                raise ValueError(f'Duplicate sample key: {key}')
            keys[side].add(key)
            split_keys[side][row['split']].add(key)
            distributions[side][(row['dataset'], row['split'])] += 1
            conversations[side][key[:3]].add(row['split'])
        old = before['split']
        expected = normalize_split(old)
        if old == 'dev' and before['dataset'] != 'emowoz':
            raise ValueError(f'Unverified dev policy outside EmoWOZ at record {index}')
        if source_map is not None and before['dataset'] == 'emowoz':
            official = source_map.get((str(before['source_dataset']), str(before['conv_id'])))
            if official is None or normalize_split(official) != expected:
                raise ValueError(f'EmoWOZ source split mismatch at record {index}')
        if after['split'] != expected:
            raise ValueError(f'Unexpected split at record {index}')
        if before['targets'] != after['targets']:
            raise ValueError(f'Target/mask changed at record {index}')
        if old == expected:
            if before != after:
                raise ValueError(f'Unchanged-split record modified at record {index}')
        else:
            changed += 1
            moved.add(tuple(str(before[k]) for k in ('dataset', 'source_dataset', 'conv_id', 'turn_id')))
            if set(before) != set(after):
                raise ValueError(f'Record fields changed at record {index}')
            for field in before.keys() - {'split', 'metadata'}:
                if before[field] != after[field]:
                    raise ValueError(f'{field} changed at record {index}')
            expected_metadata = {**before['metadata'], 'original_split': old}
            if after['metadata'] != expected_metadata:
                raise ValueError(f'Metadata changed unexpectedly at record {index}')
    if keys[0] != keys[1]:
        raise ValueError('Sample key sets differ')
    overlaps = []
    for side in range(2):
        overlap = sum(len(splits) > 1 for splits in conversations[side].values())
        overlaps.append(overlap)
        if overlap:
            raise ValueError(f'Conversation split overlap in side {side}: {overlap}')
    membership = {}
    for split in sorted(set(split_keys[0]) | set(split_keys[1])):
        old_keys, new_keys = split_keys[0][split], split_keys[1][split]
        membership[split] = dict(before=len(old_keys), after=len(new_keys),
                                 added=len(new_keys-old_keys), removed=len(old_keys-new_keys))
    for split in ('train', 'test', 'excluded'):
        if split_keys[0][split] != split_keys[1][split]:
            raise ValueError(f'{split} membership changed')
    if split_keys[1]['val'] != split_keys[0]['val'] | moved:
        raise ValueError('Validation keys differ from original val plus migrated keys')
    if split_keys[1]['dev'] or split_keys[1]['validation']:
        raise ValueError('Noncanonical validation splits remain')
    return dict(
        total_records=len(keys[0]), changed_records=changed, all_sample_keys_equal=True,
        targets_and_masks_equal=True, train_test_records_equal=True,
        excluded_records_equal=True, only_split_and_original_split_metadata_changed=True,
        conversation_overlap_counts=dict(before=overlaps[0], after=overlaps[1]),
        dev_remaining=0, split_membership=membership,
        dataset_split_distribution={name: [dict(dataset=d, split=s, count=n)
                                          for (d, s), n in sorted(counts.items())]
                                    for name, counts in zip(('before', 'after'), distributions)},
        official_emowoz_split_checked=source_map is not None,
        sha256=dict(before=_sha256(before_path), after=_sha256(after_path)),
    )


def normalize_dataset(input_path, output_path, emowoz_splits=None):
    source, destination = Path(input_path), Path(output_path)
    if source.resolve() == destination.resolve():
        raise ValueError('In-place conversion is not allowed')
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.partial')
    # Preserve unmodified JSONL lines verbatim, including train/test/excluded.
    with source.open('rb') as reader, partial.open('xb') as writer:
        for line in reader:
            if not line.strip():
                writer.write(line)
                continue
            row = json.loads(line)
            normalized = normalize_record_split(row)
            writer.write(line if normalized is row else
                         (json.dumps(normalized, ensure_ascii=False) + '\n').encode('utf-8'))
    report = verify_normalized_dataset(source, partial, emowoz_splits)
    partial.rename(destination)
    report.update(input=str(source.resolve()), output=str(destination.resolve()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'reaction_dataset.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'reaction_dataset_normalized.jsonl')
    parser.add_argument('--emowoz-splits', type=Path, default=Path('dataset/data/raw/emowoz/data-split.json'))
    args = parser.parse_args()
    report_path = args.output.with_suffix('.verification.json')
    if report_path.exists():
        raise FileExistsError(report_path)
    report = normalize_dataset(args.input, args.output, args.emowoz_splits)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

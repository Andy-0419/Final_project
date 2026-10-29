"""Inspect identical normalized (current_user, agent_response, next_user) across splits.

Run: python -m dataset.check.inspect_cross_split_triples
No raw source datasets needed. Read-only against input JSONL.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

# -------- EDIT PATHS HERE --------
INPUT_JSONL = Path('dataset/data/integration/reaction_dataset.jsonl')
OUTPUT_DIR = Path('dataset/data/analysis/cross_split_val/cross_split_inspection')
# Optional prior report. Used only for comparing the previous count.
SUMMARY_JSON = Path('dataset/data/analysis/cross_split_val/summary.json')
# ---------------------------------


def norm(value):
    # EXACTLY matches analyze_reaction_quality.py normalization.
    return ' '.join(value.casefold().split()) if isinstance(value, str) else ''


def triple_hash(record):
    triple = tuple(norm(record.get(k)) for k in ('current_user', 'agent_response', 'next_user'))
    return hashlib.sha256(json.dumps(triple, ensure_ascii=False).encode()).hexdigest()


def compact_record(record, line_no):
    return {
        'line': line_no,
        'dataset': record.get('dataset'),
        'source_dataset': record.get('source_dataset'),
        'conv_id': record.get('conv_id'),
        'turn_id': record.get('turn_id'),
        'split': record.get('split'),
        'context': record.get('context'),
        'current_user': record.get('current_user'),
        'agent_response': record.get('agent_response'),
        'next_user': record.get('next_user'),
        'metadata': record.get('metadata'),
        'targets': record.get('targets'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT_JSONL)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--summary', type=Path, default=SUMMARY_JSON)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f'Input JSONL not found: {args.input}')

    # First pass: reproduce original detector (first occurrence vs subsequent rows).
    first = {}
    groups = defaultdict(list)
    original_event_count = 0
    row_count = 0
    with args.input.open('r', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row_count += 1
            record = json.loads(line)
            h = triple_hash(record)
            split = record.get('split')
            if h in first:
                if first[h]['split'] != split:
                    original_event_count += 1
                    groups[h].append(compact_record(record, line_no))
            else:
                first[h] = {'split': split, 'line': line_no}

    # Second pass: collect *all* members of affected triples, including the
    # initial row and any same-split duplicates (necessary to assess leakage).
    affected_hashes = set(groups)
    all_groups = defaultdict(list)
    if affected_hashes:
        with args.input.open('r', encoding='utf-8') as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                h = triple_hash(record)
                if h in affected_hashes:
                    all_groups[h].append(compact_record(record, line_no))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_groups = []
    dataset_pairs = Counter()
    split_pairs = Counter()
    for idx, (h, members) in enumerate(sorted(all_groups.items(), key=lambda item: min(r['line'] for r in item[1])), 1):
        split_set = sorted({str(r['split']) for r in members})
        dataset_set = sorted({str(r['dataset']) for r in members})
        conv_set = sorted({(str(r['dataset']), str(r['source_dataset']), str(r['conv_id'])) for r in members})
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                if members[a]['split'] != members[b]['split']:
                    split_pairs[tuple(sorted((str(members[a]['split']), str(members[b]['split']))))] += 1
                    dataset_pairs[tuple(sorted((str(members[a]['dataset']), str(members[b]['dataset']))))] += 1
        report_groups.append({
            'group_id': idx,
            'triple_sha256': h,
            'splits': split_set,
            'datasets': dataset_set,
            'unique_conversations': len(conv_set),
            'member_count': len(members),
            'members': members,
        })

    jsonl_path = args.output_dir / 'cross_split_groups.jsonl'
    with jsonl_path.open('w', encoding='utf-8') as handle:
        for group in report_groups:
            handle.write(json.dumps(group, ensure_ascii=False) + '\n')

    csv_path = args.output_dir / 'cross_split_rows.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['group_id', 'line', 'dataset', 'source_dataset', 'conv_id', 'turn_id', 'split', 'current_user', 'agent_response', 'next_user'])
        for group in report_groups:
            for r in group['members']:
                writer.writerow([group['group_id'], r['line'], r['dataset'], r['source_dataset'], r['conv_id'], r['turn_id'], r['split'], r['current_user'], r['agent_response'], r['next_user']])

    txt_path = args.output_dir / 'cross_split_readable.txt'
    with txt_path.open('w', encoding='utf-8') as handle:
        handle.write(f'Cross-split events (original counting rule): {original_event_count}\n')
        handle.write(f'Affected unique triples: {len(report_groups)}\n')
        handle.write('Note: event count is not the number of unique triples or unique conversations.\n\n')
        for group in report_groups:
            handle.write('=' * 90 + '\n')
            handle.write(f"GROUP {group['group_id']} | members={group['member_count']} | splits={group['splits']} | datasets={group['datasets']} | conversations={group['unique_conversations']}\n")
            for r in group['members']:
                handle.write(f"\n  [JSONL line {r['line']}] {r['dataset']} / {r['source_dataset']} / {r['conv_id']} / turn={r['turn_id']} / split={r['split']}\n")
                handle.write(f"  Current User : {r['current_user']}\n")
                handle.write(f"  Agent        : {r['agent_response']}\n")
                handle.write(f"  Next User    : {r['next_user']}\n")
                handle.write('  Context:\n')
                for turn in r['context'] or []:
                    if isinstance(turn, dict):
                        handle.write(f"    {turn.get('role')}: {turn.get('text')}\n")
                handle.write(f"  Metadata     : {json.dumps(r['metadata'], ensure_ascii=False)}\n")

    expected = None
    if args.summary.is_file():
        try:
            expected = json.loads(args.summary.read_text(encoding='utf-8')).get('issues', {}).get('cross_split_same_triple')
        except (OSError, ValueError):
            pass
    summary = {
        'input': str(args.input), 'scanned_rows': row_count,
        'cross_split_events_original_rule': original_event_count,
        'unique_affected_triples': len(report_groups),
        'all_rows_in_affected_groups': sum(g['member_count'] for g in report_groups),
        'previous_report_events': expected,
        'matches_previous_report': None if expected is None else expected == original_event_count,
        'cross_split_member_pairs_by_split': {' / '.join(k): v for k, v in split_pairs.items()},
        'cross_split_member_pairs_by_dataset': {' / '.join(k): v for k, v in dataset_pairs.items()},
        'outputs': [str(jsonl_path), str(csv_path), str(txt_path)],
    }
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if expected is not None and expected != original_event_count:
        print('WARNING: previous report count differs. Check that both analyses use the same input JSONL.')


if __name__ == '__main__':
    main()

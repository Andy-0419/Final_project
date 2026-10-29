"""Audit suspicious conversations and optionally remove explicitly selected IDs.

Run from repository root:
 python -m dataset.check.clean_reaction_dataset --input dataset/data/integration/reaction_dataset.jsonl
 python -m dataset.check.clean_reaction_dataset --input dataset/data/integration/reaction_dataset.jsonl --apply

Heuristics only flag candidates; they NEVER trigger deletion.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from datetime import datetime

DEFAULT_EXCLUSIONS = ("failed_esconv_189", "failed_esconv_194", "failed_esconv_195")


def looks_suspicious(text: str) -> bool:
    """Conservative, language-agnostic gibberish heuristic (review only)."""
    s = text.strip()
    if not s:
        return True
    compact = re.sub(r"\s+", "", s).casefold()
    if len(compact) >= 12:
        counts = collections.Counter(compact)
        if max(counts.values()) / len(compact) >= 0.82:
            return True
        if len(set(compact)) <= 3 and len(compact) >= 18:
            return True
        if re.search(r"(.)\1{9,}", compact):
            return True
    if len(compact) <= 2 and compact.isascii() and compact.isalpha():
        return True
    return False


def iter_rows(path: Path):
    with path.open('r', encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSON at line {line_number}: {exc}') from exc
            if not isinstance(obj, dict):
                raise ValueError(f'Expected JSON object at line {line_number}')
            yield line_number, obj


def audit(path: Path, dataset: str, exclusions: set[str]):
    total = 0
    remove_counts = collections.Counter()
    dialogue_samples = collections.defaultdict(list)
    split_counts = collections.Counter()
    for _, row in iter_rows(path):
        total += 1
        key = (str(row.get('dataset')), str(row.get('conv_id')))
        split_counts[(key[0], str(row.get('split')))] += 1
        if key[0] != dataset:
            continue
        if key[1] in exclusions:
            remove_counts[key[1]] += 1
        texts = [row.get('current_user'), row.get('agent_response'), row.get('next_user')]
        for t in texts:
            if isinstance(t, str) and t.strip():
                dialogue_samples[key[1]].append(t)
    flags = []
    for cid, texts in dialogue_samples.items():
        # Repeated text across overlapping windows is intentional; use unique utterances.
        unique = list(dict.fromkeys(texts))
        hits = [t for t in unique if looks_suspicious(t)]
        if len(hits) >= 2 and len(hits) / len(unique) >= 0.4:
            flags.append({'conv_id': cid, 'flagged_unique_utterances': len(hits),
                          'unique_utterances': len(unique), 'examples': hits[:3]})
    flags.sort(key=lambda x: (-x['flagged_unique_utterances'] / x['unique_utterances'], x['conv_id']))
    return total, remove_counts, flags, split_counts


def apply_removal(path: Path, dataset: str, exclusions: set[str], expected_total: int, backup: Path):
    if backup.exists():
        raise FileExistsError(f'Backup already exists: {backup}. Choose another --backup.')
    # Validate all rows before changing original; then create a full backup.
    checked = sum(1 for _ in iter_rows(path))
    if checked != expected_total:
        raise RuntimeError('Dataset changed during audit; aborting')
    shutil.copy2(path, backup)
    tmp_name = None
    removed = collections.Counter()
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                                         dir=path.parent, prefix=path.name + '.',
                                         suffix='.tmp', delete=False) as out:
            tmp_name = out.name
            for _, row in iter_rows(path):
                if row.get('dataset') == dataset and row.get('conv_id') in exclusions:
                    removed[str(row['conv_id'])] += 1
                    continue
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_name, path)
    finally:
        if tmp_name and os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('dataset/data/integration/reaction_dataset.jsonl'))
    parser.add_argument('--dataset', default='failed_esconv')
    parser.add_argument('--exclude', nargs='*', default=list(DEFAULT_EXCLUSIONS),
                        help='Exact conv_id values to remove (default: 189, 194, 195)')
    parser.add_argument('--apply', action='store_true', help='Write cleaned JSONL, preserving a backup')
    parser.add_argument('--backup', type=Path, help='Backup path (default: timestamped sibling file)')
    parser.add_argument('--report', type=Path, help='Optional JSON audit report path')
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f'Input not found: {args.input}')
    exclusions = set(args.exclude)
    total, remove_counts, flags, splits = audit(args.input, args.dataset, exclusions)
    print(f'Input: {args.input}\nTotal records: {total}')
    print(f'Exact exclusion IDs ({args.dataset}): {sorted(exclusions)}')
    print(f'Matched records: {dict(sorted(remove_counts.items()))} (total {sum(remove_counts.values())})')
    print(f'Expected remaining: {total - sum(remove_counts.values())}')
    print(f'Heuristic review candidates: {len(flags)} (NOT automatically removed)')
    for flag in flags[:20]:
        print(f'  {flag["conv_id"]}: {flag["flagged_unique_utterances"]}/{flag["unique_utterances"]} suspicious; {flag["examples"][:2]}')
    report = {'input': str(args.input), 'dataset': args.dataset, 'total_before': total,
              'excluded_ids': sorted(exclusions), 'matched': dict(remove_counts),
              'expected_remaining': total - sum(remove_counts.values()),
              'split_counts_before': {f'{k[0]}/{k[1]}': v for k, v in sorted(splits.items())},
              'heuristic_candidates': flags, 'applied': False}
    if args.apply:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup = args.backup or args.input.with_name(args.input.name + f'.backup_{stamp}')
        removed = apply_removal(args.input, args.dataset, exclusions, total, backup)
        report['applied'] = True
        report['backup'] = str(backup)
        report['removed'] = dict(removed)
        print(f'APPLIED: removed {sum(removed.values())} records; backup: {backup}')
    else:
        print('DRY RUN: no files modified. Add --apply to remove exact IDs.')
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Report: {args.report}')


if __name__ == '__main__':
    main()

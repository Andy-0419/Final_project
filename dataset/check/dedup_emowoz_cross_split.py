"""Audit and optionally remove verified full-conversation EmoWOZ cross-split duplicates.

Dry-run: python -m dataset.check.dedup_emowoz_cross_split
Apply:   python -m dataset.check.dedup_emowoz_cross_split --apply
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

INPUT_JSONL = Path('dataset/data/integration/reaction_dataset.jsonl')
REPORT_DIR = Path('dataset/data/analysis/cross_split_val')
DIAGNOSTIC_LIMIT = 10


def norm(text):
    return ' '.join(text.split()).casefold() if isinstance(text, str) else ''


def turn_sort(row):
    s = str(row.get('turn_id', ''))
    try:
        return (0, int(s))
    except ValueError:
        return (1, s)


def diagnose_transcript(items):
    """Return (ordered normalized triple signature, nonblocking quality warnings).

    Missing turns, repeated triples and discontinuous next_user links are not
    evidence against conversation identity. Only full sequence equality is.
    """
    ordered = sorted(items, key=lambda x: (turn_sort(x[1]), x[0]))
    triples, warnings = [], []
    for line_no, row in ordered:
        raw = [row.get(k) for k in ('current_user', 'agent_response', 'next_user')]
        triple = tuple(norm(v) for v in raw)
        triples.append(triple)
        missing = [k for k, v in zip(('current_user', 'agent_response', 'next_user'), triple) if not v]
        if missing:
            warnings.append({'type': 'empty_or_missing_triple_field', 'line_no': line_no, 'fields': missing})
    positions = defaultdict(list)
    for pos, triple in enumerate(triples):
        positions[triple].append(pos)
    for indices in positions.values():
        if len(indices) > 1:
            warnings.append({'type': 'repeated_identical_triple', 'positions': indices})
    for pos, (a, b) in enumerate(zip(triples, triples[1:])):
        if a[2] != b[0]:
            warnings.append({'type': 'broken_next_user_to_current_user_link',
                             'previous_position': pos, 'next_position': pos + 1,
                             'previous_next_user': ordered[pos][1].get('next_user'),
                             'next_current_user': ordered[pos + 1][1].get('current_user')})
    if not ordered:
        return None, [{'type': 'empty_conversation'}]
    return tuple(triples), warnings


def process(input_path: Path, report_dir: Path, apply: bool, diagnostic_limit: int = DIAGNOSTIC_LIMIT):
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if diagnostic_limit < 0:
        raise ValueError('diagnostic_limit must be >= 0')
    report_dir.mkdir(parents=True, exist_ok=True)
    rows, lines = [], []
    groups = defaultdict(list)
    with input_path.open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            idx = len(rows)
            rows.append(row)
            lines.append(line_no)
            if row.get('dataset') == 'emowoz':
                key = (str(row.get('source_dataset')), str(row.get('conv_id')), str(row.get('split')))
                groups[key].append(idx)

    ids = defaultdict(set)
    for source, conv, split in groups:
        ids[(source, conv)].add(split)
    repeated_ids = {k: sorted(v) for k, v in ids.items() if len(v) > 1}

    signatures = defaultdict(list)
    warnings_by_key = {}
    warning_counts = Counter()
    for key, indices in sorted(groups.items()):
        seq, warnings = diagnose_transcript([(lines[i], rows[i]) for i in indices])
        warnings_by_key[key] = warnings
        for warning in warnings:
            warning_counts[warning['type']] += 1
        if seq is not None and len(indices) >= 2:
            signatures[(key[0], seq)].append(key)

    # Show the first N conversations that would have failed the old strict
    # reconstruction. They are now comparable; warnings are informational.
    flagged = [key for key, warnings in warnings_by_key.items() if warnings]
    chosen_conv_ids = sorted({(s, c) for s, c, _ in flagged})[:diagnostic_limit]
    diagnostic_records = []
    for source, conv in chosen_conv_ids:
        for key in sorted(k for k in flagged if k[:2] == (source, conv)):
            entries = sorted(groups[key], key=lambda i: (turn_sort(rows[i]), lines[i]))
            diagnostic_records.append({
                'source_dataset': source, 'conv_id': conv, 'split': key[2],
                'warnings': warnings_by_key[key], 'signature_available': True,
                'triples': [{
                    'jsonl_line': lines[i], 'turn_id': rows[i].get('turn_id'),
                    'current_user': rows[i].get('current_user'),
                    'agent_response': rows[i].get('agent_response'),
                    'next_user': rows[i].get('next_user'),
                } for i in entries],
            })
    diag_path = report_dir / 'emowoz_unreconstructable_top10.json'
    diag_path.write_text(json.dumps({
        'note': 'Legacy filename retained; these are warnings, NOT reconstruction failures.',
        'selected_conv_ids': [{'source_dataset': s, 'conv_id': c} for s, c in chosen_conv_ids],
        'conversations': diagnostic_records,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    readable_path = report_dir / 'emowoz_unreconstructable_top10.txt'
    with readable_path.open('w', encoding='utf-8') as f:
        f.write('All listed conversations have usable ordered-triple signatures.\n')
        for record in diagnostic_records:
            f.write(f"\n{'=' * 80}\nconv_id={record['conv_id']} | source={record['source_dataset']} | split={record['split']}\n")
            f.write('NONBLOCKING WARNINGS:\n')
            for warning in record['warnings']:
                f.write('  ' + json.dumps(warning, ensure_ascii=False) + '\n')
            f.write('ORIGINAL TRIPLES (sorted by turn_id):\n')
            for triple in record['triples']:
                f.write(f"\n  line={triple['jsonl_line']} turn_id={triple['turn_id']}\n")
                for field in ('current_user', 'agent_response', 'next_user'):
                    f.write(f'    {field}: {triple[field]}\n')

    remove = set()
    matches = []
    for (source, seq), keys in signatures.items():
        if len({k[2] for k in keys}) < 2:
            continue
        # Preserve the original split: train > dev > val > test > other.
        priority = {'train': 0, 'dev': 1, 'val': 2, 'test': 3}
        ordered = sorted(keys, key=lambda k: (priority.get(k[2], 4), k[1], k[2]))
        keep, discarded = ordered[0], ordered[1:]
        for k in discarded:
            remove.update(groups[k])
        matches.append({
            'source_dataset': source,
            'transcript_sha256': hashlib.sha256(json.dumps(seq, ensure_ascii=False).encode()).hexdigest(),
            'triple_count': len(seq),
            'kept': {'conv_id': keep[1], 'split': keep[2], 'rows': len(groups[keep])},
            'removed': [{'conv_id': k[1], 'split': k[2], 'rows': len(groups[k])} for k in discarded],
        })

    before = Counter((r.get('dataset'), r.get('split')) for r in rows)
    after = Counter((r.get('dataset'), r.get('split')) for i, r in enumerate(rows) if i not in remove)
    report = {
        'mode': 'APPLY' if apply else 'DRY_RUN', 'input': str(input_path),
        'total_rows': len(rows), 'emowoz_conversations': len(groups),
        'same_source_conv_ids_across_splits': [
            {'source_dataset': src, 'conv_id': conv, 'splits': splits}
            for (src, conv), splits in sorted(repeated_ids.items())],
        'unreconstructable_conversations': [],
        'unreconstructable_failure_counts': {},
        'conversations_with_nonblocking_warnings': len(flagged),
        'nonblocking_warning_counts': dict(warning_counts),
        'diagnostic_selected_conv_ids': len(chosen_conv_ids),
        'diagnostic_json': str(diag_path), 'diagnostic_readable': str(readable_path),
        'verified_duplicate_sets': matches, 'removed_rows': len(remove),
        'promoted_rows_to_train': 0,
        'before_by_dataset_split': {f'{k[0]}/{k[1]}': v for k, v in sorted(before.items())},
        'after_by_dataset_split': {f'{k[0]}/{k[1]}': v for k, v in sorted(after.items())},
    }
    report_path = report_dir / 'emowoz_cross_split_dedup_report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    if apply and remove:
        backup = input_path.with_suffix(input_path.suffix + '.before_emowoz_dedup.bak')
        if backup.exists():
            raise FileExistsError(f'Backup exists; refusing overwrite: {backup}')
        shutil.copy2(input_path, backup)
        temp = input_path.with_suffix(input_path.suffix + '.dedup.tmp')
        try:
            with temp.open('w', encoding='utf-8', newline='\n') as f:
                for i, row in enumerate(rows):
                    if i not in remove:
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
            os.replace(temp, input_path)
        finally:
            temp.unlink(missing_ok=True)
        print(f'Backup: {backup}')
    print(json.dumps({
        'mode': report['mode'], 'verified_duplicate_sets': len(matches),
        'removed_rows': len(remove), 'promoted_rows_to_train': 0,
        'unreconstructable_conversations': 0,
        'conversations_with_nonblocking_warnings': len(flagged),
        'nonblocking_warning_counts': dict(warning_counts),
        'diagnostic_readable': str(readable_path), 'report': str(report_path),
    }, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=INPUT_JSONL)
    p.add_argument('--report-dir', type=Path, default=REPORT_DIR)
    p.add_argument('--diagnostic-limit', type=int, default=DIAGNOSTIC_LIMIT)
    p.add_argument('--apply', action='store_true')
    args = p.parse_args()
    process(args.input, args.report_dir, args.apply, args.diagnostic_limit)


if __name__ == '__main__':
    main()

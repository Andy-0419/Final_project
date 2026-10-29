"""Check ESConv/Failed-ESConv overlap, then assign conversation-level 8:1:1 splits.

Dry run by default. Run from repository root:
 python -m dataset.check.split_failed_esconv --input dataset/data/integration/reaction_dataset.jsonl
 python -m dataset.check.split_failed_esconv --input dataset/data/integration/reaction_dataset.jsonl --apply

Only the integrated JSONL is needed. Existing ESConv splits and all other datasets
are left untouched. Any detected cross-dataset overlap blocks assignment.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import unicodedata


def normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text).casefold()).strip()


def iter_rows(path: Path):
    with path.open('r', encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f'Invalid JSON at line {lineno}: {e}') from e
                if not isinstance(row, dict):
                    raise ValueError(f'Not a JSON object at line {lineno}')
                yield lineno, row


def utterances(row: dict) -> list[tuple[str, str]]:
    """Reconstruct a turn sequence from the longest available context window."""
    turns = [(t.get('role'), t.get('text')) for t in row.get('context', [])]
    turns += [('agent', row.get('agent_response'))]
    if row.get('next_user') is not None:
        turns += [('user', row['next_user'])]
    return [(r, normalize(t)) for r, t in turns if r in ('user', 'agent') and isinstance(t, str) and t.strip()]


def fingerprints(rows: list[dict]):
    """Extract role-aware adjacent 3-turn shingles and distinctive full utterances.

    Context windows overlap, so aggregate across the conversation. Three-turn
    matches are treated as potential duplication only when sufficiently substantial.
    """
    shingles = set()
    messages = set()
    for row in rows:
        seq = utterances(row)
        for role, msg in seq:
            if len(msg) >= 40:
                messages.add((role, msg))
        for i in range(len(seq) - 2):
            tri = tuple(seq[i:i + 3])
            if sum(len(t) for _, t in tri) >= 80 and all(len(t) >= 8 for _, t in tri):
                shingles.add(tri)
    return shingles, messages


def digest(value) -> str:
    return hashlib.sha256(repr(value).encode('utf-8')).hexdigest()


def audit(path: Path):
    by_conv = defaultdict(list)
    counts = Counter()
    split_by_conv = defaultdict(set)
    for lineno, row in iter_rows(path):
        dataset = row.get('dataset')
        if dataset not in ('esconv', 'failed_esconv'):
            continue
        cid = row.get('conv_id')
        if not isinstance(cid, str) or not cid:
            raise ValueError(f'Missing conv_id at line {lineno}')
        by_conv[(dataset, cid)].append(row)
        counts[dataset] += 1
        split_by_conv[(dataset, cid)].add(row.get('split'))
    failed = sorted(k for k in by_conv if k[0] == 'failed_esconv')
    existing = sorted(k for k in by_conv if k[0] == 'esconv')
    if not failed or not existing:
        raise ValueError('Both esconv and failed_esconv must exist in the integration JSONL')
    for key in failed:
        if split_by_conv[key] != {None}:
            raise ValueError(f'Failed-ESConv already has a split: {key} = {split_by_conv[key]}')

    shingle_index = defaultdict(set)
    message_index = defaultdict(set)
    for key in existing:
        shingles, messages = fingerprints(by_conv[key])
        for item in shingles:
            shingle_index[digest(item)].add(key[1])
        for item in messages:
            message_index[digest(item)].add(key[1])

    matches = []
    for key in failed:
        shingles, messages = fingerprints(by_conv[key])
        overlap = defaultdict(lambda: [0, 0])
        for item in shingles:
            for cid in shingle_index.get(digest(item), ()):
                overlap[cid][0] += 1
        for item in messages:
            for cid in message_index.get(digest(item), ()):
                overlap[cid][1] += 1
        for cid, (n_triples, n_long) in sorted(overlap.items()):
            # A full distinctive 3-turn match, or >=2 long matching utterances.
            if n_triples >= 1 or n_long >= 2:
                matches.append({'failed_conv_id': key[1], 'esconv_conv_id': cid,
                                'shared_three_turn_windows': n_triples,
                                'shared_long_utterances': n_long})
    return counts, failed, matches


def assign(ids: list[tuple[str, str]], seed: int):
    conv_ids = [cid for _, cid in ids]
    rng = random.Random(seed)
    rng.shuffle(conv_ids)
    n = len(conv_ids)
    n_train = n * 8 // 10
    n_val = (n - n_train) // 2
    return {cid: ('train' if i < n_train else 'val' if i < n_train + n_val else 'test')
            for i, cid in enumerate(conv_ids)}


def apply(path: Path, assignments: dict[str, str], backup: Path, expected: int):
    if backup.exists():
        raise FileExistsError(f'Backup already exists: {backup}')
    if sum(1 for _ in iter_rows(path)) != expected:
        raise RuntimeError('File changed since audit')
    shutil.copy2(path, backup)
    tmp = None
    changed = 0
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='\n', dir=path.parent,
                                         prefix=path.name + '.', suffix='.tmp', delete=False) as out:
            tmp = out.name
            for _, row in iter_rows(path):
                if row.get('dataset') == 'failed_esconv':
                    cid = row['conv_id']
                    if cid not in assignments or row.get('split') is not None:
                        raise RuntimeError(f'Unexpected failed_esconv split/id: {cid}')
                    row['split'] = assignments[cid]
                    changed += 1
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    return changed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=Path('dataset/data/integration/reaction_dataset.jsonl'))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--backup', type=Path)
    ap.add_argument('--report', type=Path)
    args = ap.parse_args()
    if not args.input.is_file():
        ap.error(f'File not found: {args.input}')
    counts, failed, matches = audit(args.input)
    assignment = assign(failed, args.seed)
    split_conv = Counter(assignment.values())
    split_rows = Counter()
    for _, row in iter_rows(args.input):
        if row.get('dataset') == 'failed_esconv':
            split_rows[assignment[row['conv_id']]] += 1
    print(f'ESConv records: {counts["esconv"]}; Failed-ESConv records: {counts["failed_esconv"]}')
    print(f'Failed-ESConv conversations: {len(failed)}; potential overlaps: {len(matches)}')
    for match in matches[:30]:
        print('OVERLAP:', match)
    print('Conversation splits:', dict(sorted(split_conv.items())))
    print('Interaction splits:', dict(sorted(split_rows.items())))
    report = {'input': str(args.input), 'seed': args.seed, 'esconv_records': counts['esconv'],
              'failed_esconv_records': counts['failed_esconv'], 'failed_conversations': len(failed),
              'overlap_matches': matches, 'conversation_splits': dict(split_conv),
              'interaction_splits': dict(split_rows), 'applied': False}
    if matches:
        print('BLOCKED: potential overlaps detected. Review these before assigning splits.')
    elif args.apply:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup = args.backup or args.input.with_name(args.input.name + f'.backup_split_{stamp}')
        expected = sum(1 for _ in iter_rows(args.input))
        changed = apply(args.input, assignment, backup, expected)
        report.update(applied=True, changed_records=changed, backup=str(backup))
        print(f'APPLIED: {changed} records updated. Backup: {backup}')
    else:
        print('DRY RUN: no changes. Add --apply to write splits.')
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if matches:
        raise SystemExit(2)


if __name__ == '__main__':
    main()

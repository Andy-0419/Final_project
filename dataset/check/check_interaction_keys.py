"""Compare original interaction JSONL keys with non-terminal reaction JSONL keys.

Run from Final_project root:
python -m dataset.check.check_interaction_keys --old dialogue_policy/data/processed/esconv_interactions.jsonl --new dataset/data/reaction/esconv.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_keys(path: Path, *, reaction: bool) -> tuple[Counter, Counter, int]:
    keys: Counter[tuple[str, str, str]] = Counter()
    terminals: Counter[tuple[str, str, str]] = Counter()
    total = 0
    with path.open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = (str(row['dataset']), str(row['conv_id']), str(row['turn_id']))
                if reaction:
                    targets = row['targets']
                    term = [t for t in targets if t.get('name') == 'termination']
                    if len(term) != 1 or term[0].get('mask') is not True or term[0].get('value') not in (0, 0.0, 1, 1.0):
                        raise ValueError('termination target missing/invalid')
                    is_terminal = term[0]['value'] == 1
                    (terminals if is_terminal else keys)[key] += 1
                else:
                    keys[key] += 1
                total += 1
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'{path}:{line_no}: {exc}') from exc
    return keys, terminals, total


def show_examples(label: str, counter: Counter, limit: int = 10) -> None:
    print(f'{label}: {sum(counter.values())} occurrence(s), {len(counter)} unique key(s)')
    for key, count in sorted(counter.items())[:limit]:
        print(f'  {key} (count={count})')


def main() -> int:
    p = argparse.ArgumentParser(description='Check original vs termination-aware ESConv interaction keys')
    p.add_argument('--old', type=Path, required=True, help='Original interaction JSONL')
    p.add_argument('--new', type=Path, required=True, help='Reaction JSONL with termination targets')
    args = p.parse_args()

    old, _, old_total = load_keys(args.old, reaction=False)
    new, terminal, new_total = load_keys(args.new, reaction=True)
    missing = old - new
    unexpected = new - old
    duplicates_old = Counter({k: n for k, n in old.items() if n > 1})
    duplicates_new = Counter({k: n for k, n in new.items() if n > 1})
    overlaps = Counter({k: n for k, n in terminal.items() if k in old or k in new})
    print(f'Original rows: {old_total} | New non-terminal rows: {sum(new.values())} | Terminal rows: {sum(terminal.values())} | New total: {new_total}')
    print(f'Unique original keys: {len(old)} | Unique new non-terminal keys: {len(new)}')
    show_examples('Missing from new', missing)
    show_examples('Unexpected in new', unexpected)
    show_examples('Duplicate keys in original', duplicates_old)
    show_examples('Duplicate non-terminal keys in new', duplicates_new)
    show_examples('Terminal keys overlapping non-terminal keys', overlaps)
    ok = not (missing or unexpected or duplicates_old or duplicates_new or overlaps)
    print('RESULT:', 'PASS — all original keys preserved, no duplicate/overlap' if ok else 'FAIL — inspect differences above')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

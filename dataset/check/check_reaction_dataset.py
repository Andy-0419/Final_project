"""Sanity-check integrated Reaction-y JSONL without loading inference models.

Run from project root:
 python -m dataset.check.check_reaction_dataset --input dataset/data/integration/reaction_dataset.jsonl --emowoz-splits dataset/data/raw/emowoz/data-split.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from dataset.reaction.split_policy import normalize_split

TARGETS = ('expansion', 'question', 'termination', 'valence', 'engagement')
SPLITS = {'train', 'val', 'dev', 'test', 'excluded'}


def load_split_map(path: Path):
    raw = json.loads(path.read_text(encoding='utf-8'))
    mapping = {}
    for split, by_source in raw.items():
        if not isinstance(by_source, dict):
            raise ValueError(f'Unexpected data-split.json structure: {split}')
        for source, ids in by_source.items():
            for cid in ids:
                key = (str(source), str(cid))
                if key in mapping and mapping[key] != split:
                    raise ValueError(f'EmoWOZ cross-split duplicate: {key}')
                mapping[key] = split
    return mapping


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('dataset/data/integration/reaction_dataset.jsonl'))
    p.add_argument('--emowoz-splits', type=Path, default=None,
                   help='Path to original EmoWOZ data-split.json (recommended)')
    p.add_argument('--max-errors', type=int, default=20)
    args = p.parse_args()
    expected_splits = load_split_map(args.emowoz_splits) if args.emowoz_splits else None

    errors, warnings = [], []
    totals, split_counts, labels, sources, masks = Counter(), Counter(), Counter(), Counter(), Counter()
    confidence = defaultdict(list)
    seen_keys = set()
    conv_splits = {}
    emowoz_seen_convs = set()
    context_lengths = Counter()
    agent_expansion_equal = 0
    agent_expansion_compared = 0
    agent_question_equal = 0
    agent_question_compared = 0

    def issue(collection, line, message):
        collection.append(f'line {line}: {message}')

    with args.input.open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                issue(errors, line_no, f'Invalid JSON: {exc}')
                continue
            if not isinstance(row, dict):
                issue(errors, line_no, 'Row is not an object')
                continue
            dataset = row.get('dataset')
            source_dataset = row.get('source_dataset', dataset)
            conv_id = str(row.get('conv_id'))
            turn_id = str(row.get('turn_id'))
            split = row.get('split')
            totals[dataset] += 1
            split_counts[(dataset, split)] += 1
            sample_key = (dataset, source_dataset, conv_id, turn_id)
            if sample_key in seen_keys:
                issue(errors, line_no, f'Duplicate sample key: {sample_key}')
            seen_keys.add(sample_key)
            conv_key = (dataset, source_dataset, conv_id)
            if conv_key in conv_splits and conv_splits[conv_key] != split:
                issue(errors, line_no, f'Conversation crosses splits: {conv_key}')
            conv_splits[conv_key] = split
            if split not in SPLITS:
                issue(errors, line_no, f'Invalid or missing split: {split!r}')
            if dataset == 'emowoz':
                emowoz_seen_convs.add((str(source_dataset), conv_id))
                if expected_splits is not None:
                    expected = expected_splits.get((str(source_dataset), conv_id))
                    if expected is None:
                        issue(errors, line_no, f'EmoWOZ dialogue absent from original split: {source_dataset}/{conv_id}')
                    elif split not in (expected, normalize_split(expected)):
                        issue(errors, line_no, f'EmoWOZ split mismatch: {split!r} != {expected!r}')

            current = row.get('current_user')
            agent = row.get('agent_response')
            next_user = row.get('next_user')
            context = row.get('context')
            if not isinstance(current, str) or not current.strip():
                issue(errors, line_no, 'Missing current_user')
                continue
            if not isinstance(agent, str) or not agent.strip():
                issue(errors, line_no, 'Missing agent_response')
                continue
            if next_user is not None and (not isinstance(next_user, str) or not next_user.strip()):
                issue(errors, line_no, 'next_user must be nonempty str or None')
                continue
            if not isinstance(context, list) or not context:
                issue(errors, line_no, 'Context must be nonempty list')
            else:
                context_lengths[len(context)] += 1
                if len(context) > 6:
                    issue(warnings, line_no, f'Context length > 6: {len(context)} (if configured >6, ignore)')
                for j, turn in enumerate(context):
                    if not isinstance(turn, dict) or turn.get('role') not in ('user', 'agent') or not isinstance(turn.get('text'), str):
                        issue(errors, line_no, f'Invalid context turn at index {j}')
                if context[-1] != {'role': 'user', 'text': current}:
                    issue(errors, line_no, 'context[-1] != {role:user, text:current_user}')
                # Compare only positions: identical text may legitimately recur across turns.
                if len(context) >= 2 and context[-2].get('role') != 'agent':
                    issue(warnings, line_no, 'Context penultimate role is not agent (non-alternating dialogue?)')
                if any(context[j].get('role') == context[j-1].get('role') for j in range(1, len(context))):
                    issue(warnings, line_no, 'Consecutive same-role context turns')

            target_list = row.get('targets')
            if not isinstance(target_list, list):
                issue(errors, line_no, 'targets is not a list')
                continue
            names = [x.get('name') if isinstance(x, dict) else None for x in target_list]
            if names != list(TARGETS):
                issue(errors, line_no, f'Unexpected target order/names: {names}')
                continue
            t = {x['name']: x for x in target_list}
            terminal = next_user is None
            for name in TARGETS:
                feat = t[name]
                mask, value, source, conf = (feat.get(k) for k in ('mask', 'value', 'source', 'confidence'))
                if type(mask) is not bool:
                    issue(errors, line_no, f'{name}: mask is not bool')
                    continue
                masks[(dataset, name, mask)] += 1
                sources[(dataset, name, source)] += 1
                if mask:
                    if value is None:
                        issue(errors, line_no, f'{name}: masked-in but value is None')
                    if name in ('valence', 'engagement'):
                        if type(value) is not int or value not in (0, 1, 2):
                            issue(errors, line_no, f'{name}: invalid class {value!r}')
                        else:
                            labels[(dataset, name, value)] += 1
                    if conf is not None:
                        if not isinstance(conf, (float, int)) or not math.isfinite(conf) or not (0 <= conf <= 1):
                            issue(errors, line_no, f'{name}: invalid confidence {conf!r}')
                        else:
                            confidence[(dataset, name)].append(float(conf))
                elif value is not None:
                    issue(errors, line_no, f'{name}: masked-out but value is not None')

            expected_expansion = None if terminal else math.log1p(len(next_user.split())) - math.log1p(len(current.split()))
            expected_question = None if terminal else int('?' in next_user)
            expected_termination = int(terminal)
            if t['expansion'].get('mask') != (not terminal) or (not terminal and (not isinstance(t['expansion'].get('value'), (int, float)) or not math.isclose(t['expansion']['value'], expected_expansion, abs_tol=1e-7))) or (terminal and t['expansion'].get('value') is not None):
                issue(errors, line_no, 'expansion differs from log1p(next_user words)-log1p(current_user words)')
            if t['question'].get('mask') != (not terminal) or t['question'].get('value') != expected_question:
                issue(errors, line_no, 'question differs from ? in next_user')
            if t['termination'].get('mask') is not True or t['termination'].get('value') != expected_termination:
                issue(errors, line_no, 'termination differs from next_user is None')
            if terminal:
                for name in ('valence', 'engagement'):
                    if t[name].get('mask') is not False or t[name].get('value') is not None:
                        issue(errors, line_no, f'{name}: terminal row must be masked out')
            else:
                # Diagnostic only: equality with an agent-based calculation can happen by chance.
                agent_expansion_compared += 1
                agent_based = math.log1p(len(next_user.split())) - math.log1p(len(agent.split()))
                if math.isclose(t['expansion'].get('value', float('nan')), agent_based, abs_tol=1e-7):
                    agent_expansion_equal += 1
                agent_question_compared += 1
                if t['question'].get('value') == int('?' in agent):
                    agent_question_equal += 1
            if dataset == 'emowoz' and t['valence'].get('source') != 'human_annotation':
                issue(errors, line_no, f'EmoWOZ valence source should be human_annotation: {t["valence"].get("source")}')

    print('\n=== Reaction Integration Sanity Check ===')
    print('Samples by dataset:', dict(totals))
    print('Splits:', {f'{d}/{s}': n for (d, s), n in sorted(split_counts.items(), key=lambda x: str(x[0]))})
    print('Conversations:', len(conv_splits))
    print('Context lengths:', dict(sorted(context_lengths.items())))
    print('\nTarget masks (available/total):')
    for d in sorted(totals):
        for name in TARGETS:
            print(f'  {d:8} {name:12} {masks[(d,name,True)]:>7}/{totals[d]}')
    print('\nClass distributions:')
    for d in sorted(totals):
        for name in ('valence', 'engagement'):
            counts = [labels[(d,name,i)] for i in range(3)]
            n = sum(counts)
            print(f'  {d:8} {name:12} {counts} / fractions {[round(v/n,4) if n else 0 for v in counts]}')
    print('\nLabel sources:')
    for (d, name, source), n in sorted(sources.items(), key=lambda x: str(x[0])):
        if name in ('valence', 'engagement'):
            print(f'  {d}/{name}/{source}: {n}')
    print('\nConfidence (mean; masked-in with confidence):')
    for (d, name), vals in sorted(confidence.items()):
        if name in ('valence', 'engagement'):
            print(f'  {d}/{name}: {sum(vals)/len(vals):.4f} (n={len(vals)})')
    if expected_splits is not None:
        print(f'\nEmoWOZ original split mapping: {len(expected_splits)} dialogues; observed {len(emowoz_seen_convs)} dialogues')
        print('  Note: some original dialogues may have no eligible reaction triple.')
    print('\nAgent-response diagnostic (not a proof for model-inferred labels):')
    print(f'  expansion also matches agent-based formula: {agent_expansion_equal}/{agent_expansion_compared}')
    print(f'  question equals question-mark presence in agent: {agent_question_equal}/{agent_question_compared} (chance agreement is normal)')
    print('  Valence/engagement input cannot be proven from stored labels alone; inspect analyzer/predictor call path.')
    print(f'\nERRORS: {len(errors)}  WARNINGS: {len(warnings)}')
    for e in errors[:args.max_errors]:
        print('  ERROR', e)
    for w in warnings[:args.max_errors]:
        print('  WARN ', w)
    if len(errors) > args.max_errors:
        print(f'  ... {len(errors)-args.max_errors} more errors')
    if len(warnings) > args.max_errors:
        print(f'  ... {len(warnings)-args.max_errors} more warnings')
    if errors:
        raise SystemExit(1)
    print('PASS: all hard checks passed')


if __name__ == '__main__':
    main()

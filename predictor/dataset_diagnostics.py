"""Read-only diagnostics for integrated reactions; never constructs model inputs.

One JSONL pass, linear integrity checks, and bounded issue examples. Encoder
pretraining corpora are outside the scope of these checks.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SPLITS = ('train', 'val', 'test')
TASKS = ('expansion', 'question', 'termination', 'engagement', 'valence')


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def _write_csv(path, rows, fieldnames=None):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_dataset_diagnostics(dataset_path, output_dir):
    """Save aggregate and dataset × split statistics without changing rows.

    Dataset groups use both dataset and source_dataset. Mask-valid count follows
    the loader's bool(mask) convention; invalid unmasked values are reported and
    excluded from numeric summaries (numeric_valid_count records this difference).
    Empty groups have zero counts/rates and null continuous statistics.
    """
    from .data import sample_key

    counts = Counter()
    excluded_splits = Counter()
    groups = {}
    datasets = set()
    issues = {}
    seen_keys = {}
    conversations = defaultdict(set)
    total = 0

    def issue(code, severity, line, detail):
        entry = issues.setdefault(code, {'severity': severity, 'count': 0, 'examples': []})
        entry['count'] += 1
        if len(entry['examples']) < 20:
            entry['examples'].append({'line': line, 'detail': detail})

    def bucket(group, task):
        return groups.setdefault((*group, task), {'total': 0, 'valid': 0, 'values': []})

    with Path(dataset_path).open(encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('record must be an object')
            except (ValueError, TypeError) as exc:
                issue('invalid_json_record', 'error', line_no, str(exc))
                continue
            dataset = str(row.get('dataset', '<missing>'))
            source = str(row.get('source_dataset', '<missing>'))
            datasets.add((dataset, source))
            split = row.get('split')
            if split not in SPLITS:
                excluded_splits[str(split)] += 1
                issue('unsupported_split', 'warning', line_no, str(split))
            try:
                key = sample_key(row)
                if key in seen_keys:
                    issue('duplicate_sample_key', 'error', line_no,
                          {'key': key, 'first_line': seen_keys[key]})
                else:
                    seen_keys[key] = line_no
                conversations[(dataset, source, str(row['conv_id']))].add(str(split))
            except KeyError as exc:
                issue('missing_identity_field', 'error', line_no, str(exc))
            context = row.get('context')
            if (not isinstance(context, list) or not context
                    or 'current_user' not in row
                    or context[-1] != {'role': 'user', 'text': row.get('current_user')}):
                issue('context_current_user_mismatch', 'error', line_no, 'context must end with current_user')
            targets = row.get('targets', [])
            by_name = {}
            if not isinstance(targets, list):
                issue('invalid_targets', 'error', line_no, 'targets must be a list')
                targets = []
            for target in targets:
                if not isinstance(target, dict) or not isinstance(target.get('name'), str):
                    issue('invalid_target', 'error', line_no, 'target requires a name')
                    continue
                name = target['name']
                if name in by_name:
                    issue('duplicate_target', 'error', line_no, name)
                by_name[name] = target
            if 'next_user' not in row:
                issue('missing_next_user', 'error', line_no, 'next_user field missing')
            else:
                term = by_name.get('termination', {})
                if not term.get('mask') or term.get('value') != int(row['next_user'] is None):
                    issue('termination_next_user_mismatch', 'error', line_no,
                          'termination must be unmasked and equal int(next_user is None)')
            if split in SPLITS:
                counts[(dataset, source, split)] += 1
            for task in TASKS:
                target = by_name.get(task)
                if target is None:
                    issue('missing_target', 'error', line_no, task)
                    target = {}
                if target.get('mask') not in (True, False) or 'mask' not in target:
                    issue('invalid_mask', 'error', line_no, task)
                valid = bool(target.get('mask'))
                value = target.get('value')
                numeric = False
                if valid:
                    try:
                        number = float(value)
                        allowed = (0, 1) if task in ('question', 'termination') else (0, 1, 2)
                        numeric = bool(np.isfinite(number) and (task == 'expansion' or number in allowed))
                    except (ValueError, TypeError, OverflowError):
                        pass
                    if not numeric:
                        issue('invalid_label_value', 'error', line_no, {'task': task, 'value': repr(value)})
                if split in SPLITS:
                    for group in ((dataset, source, split), (dataset, '__all__', split),
                                  ('__all__', '__all__', split)):
                        b = bucket(group, task)
                        b['total'] += 1
                        b['valid'] += int(valid)
                        if numeric:
                            b['values'].append(number)

    for identity, splits in conversations.items():
        if len(splits) > 1:
            issue('conversation_split_overlap', 'error', None,
                  {'conversation': list(identity), 'splits': sorted(splits)})
    distribution = []
    aggregate_counts = Counter()
    for (dataset, source, split), count in counts.items():
        aggregate_counts[(dataset, '__all__', split)] += count
    output_groups = [(d, '__all__') for d in sorted({d for d, _ in datasets})] + sorted(datasets)
    for dataset, source in output_groups:
        group_counts = aggregate_counts if source == '__all__' else counts
        n = sum(group_counts[(dataset, source, s)] for s in SPLITS)
        for split in SPLITS:
            count = group_counts[(dataset, source, split)]
            split_total = sum(v for (d, src, s), v in counts.items() if s == split)
            distribution.append(dict(group_level='dataset' if source == '__all__' else 'source_dataset',
                                     dataset=dataset, source_dataset=source, split=split,
                                     count=count, dataset_total=n,
                                     fraction_within_dataset=count / n if n else 0.,
                                     fraction_within_split=count / split_total if split_total else 0.))
    labels, masks = [], []
    for dataset, source in [('__all__', '__all__'), *output_groups]:
        for split in SPLITS:
            for task in TASKS:
                b = bucket((dataset, source, split), task)
                n, valid = b['total'], b['valid']
                level = 'split' if dataset == '__all__' else ('dataset' if source == '__all__' else 'source_dataset')
                common = dict(group_level=level, dataset=dataset, source_dataset=source, split=split, task=task,
                              total_count=n, valid_count=valid, masked_count=n-valid,
                              valid_ratio=valid/n if n else 0., masked_ratio=(n-valid)/n if n else 0.)
                masks.append(common)
                values = np.asarray(b['values'], dtype=float)
                stats = dict(common, numeric_valid_count=len(values), invalid_valid_count=valid-len(values))
                for name in ('mean', 'std', 'min', 'max', 'q01', 'q05', 'q25', 'q50', 'q75', 'q95', 'q99'):
                    stats[name] = None
                if task == 'expansion' and len(values):
                    stats.update(mean=float(values.mean()), std=float(values.std()),
                                 min=float(values.min()), max=float(values.max()))
                    stats.update(zip(('q01', 'q05', 'q25', 'q50', 'q75', 'q95', 'q99'),
                                     np.quantile(values, [.01, .05, .25, .5, .75, .95, .99]).tolist()))
                for cls in range(3):
                    applicable = task != 'expansion' and (cls < 2 or task in ('engagement', 'valence'))
                    count = int(np.count_nonzero(values == cls)) if applicable else None
                    stats[f'class_{cls}_count'] = count
                    stats[f'class_{cls}_ratio'] = count/len(values) if applicable and len(values) else (0. if applicable else None)
                labels.append(stats)
    integrity = {
        'scope': 'Integrated reaction JSONL only; R3/R4 encoder pretraining versus Predictor evaluation leakage is not assessed.',
        'policy': 'Report only; existing training validation and stopping policy remain unchanged.',
        'example_limit_per_issue': 20, 'issues': issues,
        'severity_counts': dict(Counter({severity: sum(i['count'] for i in issues.values() if i['severity'] == severity)
                                         for severity in ('error', 'warning')})),
    }
    report = dict(schema_version=1, dataset_path=str(Path(dataset_path).resolve()),
                  total_records=total, supported_split_records=sum(counts.values()),
                  excluded_split_counts=dict(excluded_splits),
                  conventions={'std': 'population (ddof=0)', 'quantiles': 'NumPy linear interpolation',
                               'class_ratio_denominator': 'numeric_valid_count',
                               'empty_group_ratio': 0, 'missing_target': 'counted as masked and reported as error'},
                  dataset_split_distribution=distribution, task_label_distribution=labels,
                  task_mask_distribution=masks, data_integrity=integrity)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for filename, data in (('dataset_diagnostics.json', report), ('data_integrity_report.json', integrity)):
        (out / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                               default=_json_default, allow_nan=False), encoding='utf-8')
    for filename, data in (('dataset_split_distribution.csv', distribution),
                           ('task_label_distribution.csv', labels), ('task_mask_distribution.csv', masks)):
        fields = (['group_level', 'dataset', 'source_dataset', 'split', 'count', 'dataset_total',
                   'fraction_within_dataset', 'fraction_within_split'] if not data else None)
        _write_csv(out / filename, data, fields)
    return report

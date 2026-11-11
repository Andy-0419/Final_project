"""Run with python -m clustering.run_experiment from repository root."""
import gc
import csv
import importlib.metadata
import json
import os
import tempfile
import platform
import sys
import traceback
import warnings
from datetime import datetime
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .config import parse_args
from .data_loader import load_data
from .preprocessing import preprocess
from .clustering import make_model, assign
from .evaluation import evaluate
from .stability import stability
from .resources import Measure
from .report import report, write_csv


def grid(args):
    for algorithm in args.algorithms:
        if algorithm == 'kmeans':
            for k in args.k_values:
                yield algorithm, {'k': k}
        elif algorithm == 'gmm':
            for k, covariance in product(args.k_values, args.covariance_types):
                yield algorithm, {'k': k, 'covariance_type': covariance}
        else:
            for size, samples in product(args.min_cluster_sizes, args.min_samples_values):
                yield algorithm, {'min_cluster_size': size, 'min_samples': samples,
                                  'algorithm': getattr(args, 'hdbscan_algorithm', 'boruvka_kdtree'),
                                  'core_dist_n_jobs': args.threads,
                                  'neighbor_backend': getattr(args, 'hdbscan_neighbor_backend', 'kdtree')}


def run(args):
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    output = Path(args.resume_run) if getattr(args, 'resume_run', None) else Path(args.output_dir) / ('run_' + stamp)
    prior_manifest = None
    if getattr(args, 'resume_run', None):
        prior_manifest = json.loads((output / 'data_manifest.json').read_text(encoding='utf-8'))
        if prior_manifest.get('test_evaluated') or (output / 'test_evaluation_lock.json').exists():
            raise ValueError('Cannot resume a sweep after test evaluation has been reserved or completed')
        previous = json.loads((output / 'config.json').read_text(encoding='utf-8'))
        changes = [k for k, v in previous.items() if k not in ('config', 'resume_run', 'output_dir', 'joblib_temp_folder') and getattr(args, k, None) != v]
        if changes:
            raise ValueError(f'Resume settings differ: {changes}')
    for folder in ('labels', 'models', 'figures'):
        (output / folder).mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    print('Output:', output, flush=True)
    x, keys, rows, split, manifest = load_data(args.embedding_path, args.metadata_path, args.duplicate_policy)
    if prior_manifest and any(manifest[k]['sha256'] != prior_manifest[k]['sha256'] for k in ('embedding', 'metadata')):
        raise ValueError('Input files changed since interrupted run')
    manifest['environment'] = {'python': sys.version, 'platform': platform.platform(),
                               'packages': {m: importlib.metadata.version(m) for m in
                                            ('numpy', 'scipy', 'scikit-learn', 'hdbscan', 'psutil', 'matplotlib', 'joblib', 'threadpoolctl')},
                               'backend': 'cpu', 'threads': args.threads, 'parallel_backend': 'loky',
                               'worker_native_threads': 1, 'memory_scope': 'summed_process_tree_rss',
                               'memory_sampling_interval_ms': 50}
    ids = {}
    for s, limit in [('train', args.max_train_samples), ('val', args.max_val_samples)]:
        ids[s] = np.flatnonzero(split == s)
        if limit is not None and len(ids[s]) > limit:
            ids[s] = np.sort(np.random.default_rng(args.random_seed).choice(ids[s], limit, replace=False))
    # Discard test vectors before any transformation, modeling or metric calculation.
    used = np.concatenate([ids['train'], ids['val']])
    x, keys, rows, split = x[used], keys[used], [rows[i] for i in used], split[used]
    manifest['used_split_counts'] = {s: int((split == s).sum()) for s in ('train', 'val')}
    if 'hdbscan' in args.algorithms and args.threads > 1 and len(ids['train']) > 16384:
        temporary = getattr(args, 'joblib_temp_folder', None) or os.environ.get('JOBLIB_TEMP_FOLDER') or tempfile.gettempdir()
        if not str(Path(temporary).resolve()).isascii():
            raise ValueError('Loky resource tracker requires an ASCII temporary path. '
                             'Set --joblib-temp-folder or JOBLIB_TEMP_FOLDER to a writable ASCII directory.')
        Path(temporary).mkdir(parents=True, exist_ok=True)
        os.environ['JOBLIB_TEMP_FOLDER'] = str(Path(temporary).resolve())
        manifest['environment']['joblib_temp_folder'] = os.environ['JOBLIB_TEMP_FOLDER']
    manifest['diagnostic_subset'] = bool(args.max_train_samples or args.max_val_samples)
    manifest['test_evaluated'] = False
    manifest['representation'] = getattr(args, 'representation_name', 'R4-C-h')
    (output / 'data_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with (output / 'aligned_metadata.jsonl').open('w', encoding='utf-8') as f:
        for k, r in zip(keys, rows):
            f.write(json.dumps({'key': str(k), **r}, ensure_ascii=False) + '\n')
    def restore(filename):
        path = output / filename
        if not getattr(args, 'resume_run', None) or not path.exists() or not path.stat().st_size:
            return []
        def value(v):
            if v == '':
                return np.nan
            try:
                return float(v) if any(c in v.lower() for c in ('.', 'e', 'nan', 'inf')) else int(v)
            except (ValueError, TypeError):
                return v
        return [{k: value(v) for k, v in r.items()} for r in csv.DictReader(path.open(encoding='utf-8', newline=''))]
    metrics, stable, distributions = restore('metrics.csv'), restore('stability.csv'), restore('cluster_distribution.csv')
    errors_path = output / 'errors.json'
    errors = json.loads(errors_path.read_text(encoding='utf-8')) if getattr(args, 'resume_run', None) and errors_path.exists() else []
    preprocessing = []
    complete = {r['experiment'] for r in stable}
    for dimension in ([None] if not getattr(args, 'skip_raw', False) else []) + args.pca_dimensions:
        condition = 'raw' if dimension is None else f'pca{dimension}'
        transformer_path = output / 'models' / f'{condition}.joblib'
        reused = bool(getattr(args, 'resume_run', None) and dimension is not None and transformer_path.exists())
        with Measure() as prep:
            if reused:
                transformer = joblib.load(transformer_path)
                z = transformer.transform(x)
            else:
                z, transformer = preprocess(x, split, dimension, args.random_seed)
        preprocessing.append({'condition': condition, 'time_s': prep.seconds, 'peak_memory_mb': prep.peak_mb,
                              'input_dimension': x.shape[1], 'output_dimension': z.shape[1],
                              'reused_saved_pca': reused,
                              'explained_variance_ratio_sum': float(transformer.explained_variance_ratio_.sum())
                              if transformer is not None else 1.})
        if transformer is not None:
            joblib.dump(transformer, transformer_path)
        train = z[split == 'train']
        for algorithm, params in grid(args):
            name = condition + '_' + algorithm + '_' + '_'.join(f'{k}{v}' for k, v in params.items())
            if name in complete:
                print('Already complete:', name, flush=True)
                continue
            metrics = [r for r in metrics if r['experiment'] != name]
            stable = [r for r in stable if r['experiment'] != name]
            distributions = [r for r in distributions if r['experiment'] != name]
            errors = [r for r in errors if r['experiment'] != name]
            print('Running', name, flush=True)
            try:
                cache = output / '_hdbscan_cache' if algorithm == 'hdbscan' else None
                # Main fit is always cold; cache only repeated stability trees.
                model = make_model(algorithm, params, args.random_seed)
                (output / 'models' / f'{name}.parameters.json').write_text(
                    json.dumps({k: str(v) if isinstance(v, float) and not np.isfinite(v) else v
                                for k, v in model.get_params().items()},
                               indent=2, default=str, allow_nan=False), encoding='utf-8')
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter('always')
                    with Measure() as fit, joblib.parallel_backend('loky', inner_max_num_threads=1):
                        model.fit(train)
                    for s in ('train', 'val'):
                        idx = np.flatnonzero(split == s)
                        with Measure() as prediction:
                            labels, extras = assign(model, algorithm, z[idx], training=s == 'train')
                        result, counts = evaluate(z[idx], labels, [rows[i] for i in idx], args.silhouette_sample_size, args.random_seed)
                        result.update(experiment=name, algorithm=algorithm, condition=condition, split=s,
                                      parameters=json.dumps(params), fit_time_s=fit.seconds,
                                      prediction_time_s=prediction.seconds,
                                      peak_memory_mb=max(fit.peak_mb, prediction.peak_mb),
                                      fit_peak_memory_mb=fit.peak_mb, prediction_peak_memory_mb=prediction.peak_mb,
                                      fit_memory_increment_mb=fit.increment_mb,
                                      memory_scope='summed_process_tree_rss', memory_sampling_interval_ms=50,
                                      fit_parallel_backend='loky',
                                      converged=getattr(model, 'converged_', True),
                                      iterations=getattr(model, 'n_iter_', None))
                        for field in ('max_probability', 'entropy', 'membership_strength'):
                            if field in extras:
                                result[field + '_mean'] = float(extras[field].mean())
                                result[field + '_std'] = float(extras[field].std())
                        if algorithm == 'gmm':
                            result.update(bic=float(model.bic(z[idx])), aic=float(model.aic(z[idx])))
                        np.savez_compressed(output / 'labels' / f'{name}_{s}.npz',
                                            keys=keys[idx], row_indices=np.array([rows[i]['_embedding_row_index'] for i in idx]), labels=labels, **extras)
                        metrics.append(result)
                        distributions.extend({'experiment': name, 'split': s, 'cluster': c, 'count': n}
                                             for c, n in sorted(counts.items()))
                    joblib.dump({'model': model, 'condition': condition, 'algorithm': algorithm,
                                 'parameters': params, 'input_dimension': x.shape[1],
                                 'main_metrics': [r for r in metrics if r['experiment'] == name]},
                                output / 'models' / f'{name}.joblib')
                    write_csv(output / 'metrics.csv', metrics)
                    write_csv(output / 'cluster_distribution.csv', distributions)
                    stable.extend({'experiment': name, **r} for r in stability(
                        algorithm, params, train, z[split == 'val'], args.random_seed, args.stability_repeats, cache_dir=cache))
                    errors.extend({'experiment': name, 'warning': str(w.message)} for w in captured)
                del model
                gc.collect()
            except Exception as exc:
                errors.append({'experiment': name, 'error': str(exc), 'traceback': traceback.format_exc()})
                print('ERROR', name, str(exc), flush=True)
            # Checkpoint all tables after every candidate.
            write_csv(output / 'metrics.csv', metrics)
            write_csv(output / 'stability.csv', stable)
            write_csv(output / 'cluster_distribution.csv', distributions)
            (output / 'errors.json').write_text(json.dumps(errors, indent=2), encoding='utf-8')
    write_csv(output / 'preprocessing.csv', preprocessing)
    report(output, manifest, metrics, stable, distributions, errors)
    print('Completed:', output, flush=True)
    if any('error' in e for e in errors):
        raise RuntimeError('Some experiments failed; inspect errors.json')
    return output


def main():
    args = parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)


if __name__ == '__main__':
    main()

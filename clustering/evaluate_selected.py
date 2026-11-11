"""Evaluate one researcher-selected saved candidate on test, once per run."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .data_loader import load_data, fingerprint
from .clustering import assign
from .evaluation import evaluate
from .resources import Measure
from .report import write_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--experiment', required=True, help='Exact candidate stem from models/*.joblib')
    args = parser.parse_args()
    root = Path(args.run_dir)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    manifest = json.loads((root / 'data_manifest.json').read_text(encoding='utf-8'))
    if Path(args.experiment).name != args.experiment:
        parser.error('experiment must be a candidate name, without a path')
    for field, source in [('embedding', 'embedding_path'), ('metadata', 'metadata_path')]:
        if fingerprint(config[source])['sha256'] != manifest[field]['sha256']:
            raise ValueError('Input changed since sweep: ' + field)
    bundle = joblib.load(root / 'models' / (args.experiment + '.joblib'))
    x, keys, rows, split, _ = load_data(config['embedding_path'], config['metadata_path'], config['duplicate_policy'])
    ids = np.flatnonzero(split == 'test')
    test = x[ids]
    if bundle['condition'] != 'raw':
        transformer = joblib.load(root / 'models' / (bundle['condition'] + '.joblib'))
        test = transformer.transform(test)
    # Exclusive creation disallows trying a second candidate on the same test set.
    with (root / 'test_evaluation_lock.json').open('x', encoding='utf-8') as f:
        json.dump({'experiment': args.experiment, 'status': 'reserved'}, f)
    with threadpool_limits(limits=config['threads']):
        with Measure() as prediction:
            labels, extras = assign(bundle['model'], bundle['algorithm'], test)
        result, counts = evaluate(test, labels, [rows[i] for i in ids],
                                  config['silhouette_sample_size'], config['random_seed'])
    result.update(experiment=args.experiment, split='test', prediction_time_s=prediction.seconds,
                  peak_memory_mb=prediction.peak_mb)
    for field in ('max_probability', 'entropy', 'membership_strength'):
        if field in extras:
            result[field + '_mean'] = float(extras[field].mean())
    if bundle['algorithm'] == 'gmm':
        result.update(bic=float(bundle['model'].bic(test)), aic=float(bundle['model'].aic(test)))
    np.savez_compressed(root / 'labels' / (args.experiment + '_test.npz'), keys=keys[ids],
                        row_indices=np.array([rows[i]['_embedding_row_index'] for i in ids]), labels=labels, **extras)
    write_csv(root / 'test_metrics.csv', [result])
    write_csv(root / 'test_cluster_distribution.csv', [{'cluster': c, 'count': n} for c, n in sorted(counts.items())])
    (root / 'test_evaluation_lock.json').write_text(json.dumps({'experiment': args.experiment, 'status': 'completed'}), encoding='utf-8')
    manifest.update(test_evaluated=True, selected_experiment=args.experiment)
    (root / 'data_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    with (root / 'clustering_report.md').open('a', encoding='utf-8') as f:
        f.write(f'\n\n## Subsequent one-time test evaluation\nResearcher-selected candidate: {args.experiment}. '
                'Test has now been evaluated; see test_metrics.csv. The sweep comparison above uses validation only.\n')
    print('Saved one-time test evaluation:', root / 'test_metrics.csv')


if __name__ == '__main__':
    main()

"""Synthetic end-to-end checks plus rejection of alignment and leakage errors."""
import json
import tempfile
from pathlib import Path
from argparse import Namespace
import numpy as np
from sklearn.datasets import make_blobs
from threadpoolctl import threadpool_limits
from .run_experiment import run
from .data_loader import load_data


def main():
    root = Path('clustering/outputs/synthetic_input')
    root.mkdir(parents=True, exist_ok=True)
    x, truth = make_blobs(n_samples=300, n_features=8, centers=3, cluster_std=.4, random_state=42)
    rows = [{'dataset': 'synthetic', 'source_dataset': 'synthetic', 'conv_id': str(i), 'turn_id': '1',
             'split': 'train' if i < 210 else 'val' if i < 270 else 'test',
             'agent_response': f'response {i}', 'current_user': f'user {i}', 'next_user': f'next {i}'} for i in range(len(x))]
    keys = np.array([f'synthetic|synthetic|{i}|1' for i in range(len(x))])
    # Shuffle metadata deliberately; NPZ order must win.
    (root / 'metadata.jsonl').write_text('\n'.join(json.dumps(r) for r in reversed(rows)), encoding='utf-8')
    np.savez_compressed(root / 'embeddings.npz', keys=keys, embeddings=x.astype(np.float32))
    _, actual_keys, aligned, _, _ = load_data(root / 'embeddings.npz', root / 'metadata.jsonl')
    assert np.array_equal(actual_keys, keys) and aligned[0]['conv_id'] == '0'
    with tempfile.TemporaryDirectory(dir=root) as temp:
        path = Path(temp) / 'bad.jsonl'
        bad = [dict(r) for r in rows]
        bad[-1].update({k: rows[0][k] for k in ('agent_response', 'current_user', 'next_user')})
        path.write_text('\n'.join(json.dumps(r) for r in bad), encoding='utf-8')
        try:
            load_data(root / 'embeddings.npz', path)
        except ValueError as exc:
            assert 'duplicate interaction' in str(exc)
        else:
            raise AssertionError('Cross-split duplicates accepted')
    args = Namespace(embedding_path=str(root / 'embeddings.npz'), metadata_path=str(root / 'metadata.jsonl'),
                     output_dir='clustering/outputs/smoke', algorithms=['kmeans', 'gmm', 'hdbscan'],
                     k_values=[3], min_cluster_sizes=[15], min_samples_values=[5], random_seed=42,
                     pca_dimensions=[4], silhouette_sample_size=100, stability_repeats=3,
                     covariance_types=['diag'], threads=2, max_train_samples=None, max_val_samples=None,
                     duplicate_policy='error')
    args.representation_name = 'synthetic_blobs'
    args.hdbscan_neighbor_backend = 'brute'
    with threadpool_limits(limits=2):
        output = run(args)
    import csv
    metrics = list(csv.DictReader((output / 'metrics.csv').open()))
    assert len(metrics) == 12
    assert {r['algorithm'] for r in metrics} == {'kmeans', 'gmm', 'hdbscan'}
    assert not any(r['split'] == 'test' for r in metrics)
    assert not json.loads((output / 'errors.json').read_text())
    for path in (output / 'labels').glob('*.npz'):
        d = np.load(path)
        assert len(d['labels']) == len(d['keys']) == len(d['row_indices'])
        assert not any('|270|' in k for k in d['keys'])
        if 'probabilities' in d.files:
            np.testing.assert_allclose(d['probabilities'].sum(axis=1), 1)
            assert np.isfinite(d['entropy']).all()
    args.resume_run = str(output)
    with threadpool_limits(limits=2):
        assert run(args) == output
    resumed = list(csv.DictReader((output / 'metrics.csv').open()))
    assert len(resumed) == 12
    from unittest.mock import patch
    from .evaluate_selected import main as evaluate_test
    argv = ['evaluate_selected', '--run-dir', str(output), '--experiment', 'raw_kmeans_k3']
    with patch('sys.argv', argv):
        evaluate_test()
    assert (output / 'test_metrics.csv').exists()
    try:
        with patch('sys.argv', argv):
            evaluate_test()
    except FileExistsError:
        pass
    else:
        raise AssertionError('Second test evaluation was allowed')
    try:
        run(args)
    except ValueError as exc:
        assert 'after test evaluation' in str(exc)
    else:
        raise AssertionError('Sweep resumed after test evaluation')
    print('PASS: all CPU algorithms, raw/PCA, stability, artifacts, alignment, leakage rejection, sweep test exclusion, one-time synthetic test')


if __name__ == '__main__':
    main()

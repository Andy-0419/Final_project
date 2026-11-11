"""Verify exact CPU neighbor adapter against a saved KDTree reference."""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .clustering import assign
from .hdbscan_cpu import ExactBrutePredictionData, ExactBruteQuery


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-run', required=True)
    args = parser.parse_args()
    root = Path(args.reference_run)
    path = next((root / 'models').glob('raw_hdbscan*min_samples5_*.joblib'))
    model = joblib.load(path)['model']
    if isinstance(model.prediction_data_.tree, ExactBruteQuery):
        raise ValueError('Reference must use the original KDTree neighbor backend')
    saved = np.load(root / 'labels' / (path.stem + '_val.npz'))
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    with np.load(config['embedding_path']) as source:
        lookup = {k: i for i, k in enumerate(source['keys'])}
        x = source['embeddings'][[lookup[k] for k in saved['keys']]]
    old_core = model.prediction_data_.core_distances.copy()
    with threadpool_limits(limits=4):
        model._prediction_data = ExactBrutePredictionData(
            model._raw_data, model.condensed_tree_, model.min_samples, metric='euclidean')
        started = time.perf_counter()
        labels, extras = assign(model, 'hdbscan', x)
        elapsed = time.perf_counter() - started
    result = {'reference_model': str(path.resolve()),
              'reference_model_class': type(model).__module__ + '.' + type(model).__name__,
              'samples': len(x), 'label_mismatches': int((labels != saved['labels']).sum()),
              'max_strength_error': float(np.max(np.abs(extras['membership_strength'] - saved['membership_strength']))),
              'max_core_distance_error': float(np.max(np.abs(old_core-model.prediction_data_.core_distances))),
              'cpu_brute_prediction_seconds': elapsed}
    print(result)
    np.testing.assert_array_equal(labels, saved['labels'])
    np.testing.assert_allclose(extras['membership_strength'], saved['membership_strength'], atol=1e-6)
    np.testing.assert_allclose(model.prediction_data_.core_distances, old_core, atol=1e-10)
    (root / 'exact_cpu_neighbor_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

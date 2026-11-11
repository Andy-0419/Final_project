"""Pairwise stability on identical validation samples; report noise scope."""
from itertools import combinations
import numpy as np
import joblib
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from .clustering import make_model, assign
from .resources import Measure


def stability(algorithm, params, train, validation, seed, repeats, fraction=.8, cache_dir=None):
    records = []
    modes = ['subsample'] if algorithm == 'hdbscan' else ['seed', 'subsample']
    for mode in modes:
        assignments = []
        timings = []
        for repeat in range(repeats):
            rng = np.random.default_rng(seed + repeat)
            ids = (rng.choice(len(train), max(2, int(len(train)*fraction)), replace=False)
                   if mode == 'subsample' else np.arange(len(train)))
            model = make_model(algorithm, params, seed + repeat, cache_dir)
            with Measure() as fit, joblib.parallel_backend('loky', inner_max_num_threads=1):
                model.fit(train[ids])
            with Measure() as prediction:
                labels, _ = assign(model, algorithm, validation)
            assignments.append(labels)
            timings.append((fit, prediction))
        for i, j in combinations(range(repeats), 2):
            a, b = assignments[i], assignments[j]
            for scope in ('all_including_noise', 'both_assigned'):
                mask = np.ones(len(a), dtype=bool) if scope == 'all_including_noise' else (a >= 0) & (b >= 0)
                valid = mask.sum() >= 2
                records.append({'mode': mode, 'repeat_a': i, 'repeat_b': j, 'scope': scope,
                                'sample_count': int(mask.sum()), 'evaluation_split': 'val',
                                'subsample_fraction': fraction if mode == 'subsample' else 1.,
                                'ari': float(adjusted_rand_score(a[mask], b[mask])) if valid else np.nan,
                                'nmi': float(normalized_mutual_info_score(a[mask], b[mask])) if valid else np.nan,
                                'reason': '' if valid else 'Fewer than two common assigned samples',
                                'fit_time_a_s': timings[i][0].seconds, 'fit_time_b_s': timings[j][0].seconds,
                                'prediction_time_a_s': timings[i][1].seconds, 'prediction_time_b_s': timings[j][1].seconds,
                                'peak_memory_mb': max(timings[i][0].peak_mb, timings[j][0].peak_mb,
                                                      timings[i][1].peak_mb, timings[j][1].peak_mb),
                                'tree_cache_enabled': cache_dir is not None})
    return records

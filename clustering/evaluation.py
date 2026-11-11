from collections import Counter
import numpy as np
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score)


def evaluate(x, labels, rows, sample_size, seed, small_threshold=30):
    mask = labels >= 0
    counts = Counter(labels[mask].tolist())
    sizes = np.array(list(counts.values()))
    result = {'sample_count': len(x), 'cluster_count': len(counts), 'coverage': float(mask.mean()),
              'noise_ratio': float((~mask).mean()), 'min_cluster_size': int(sizes.min()) if len(sizes) else 0,
              'max_cluster_size': int(sizes.max()) if len(sizes) else 0,
              'small_cluster_ratio': float((sizes < small_threshold).mean()) if len(sizes) else np.nan,
              'size_cv': float(sizes.std()/sizes.mean()) if len(sizes) else np.nan,
              'silhouette': np.nan, 'davies_bouldin': np.nan, 'calinski_harabasz': np.nan,
              'metric_reason': '', 'distance': 'euclidean', 'small_cluster_threshold': small_threshold}
    a, y = x[mask], labels[mask]
    if 2 <= len(counts) < len(a):
        result['davies_bouldin'] = float(davies_bouldin_score(a, y))
        result['calinski_harabasz'] = float(calinski_harabasz_score(a, y))
        rng = np.random.default_rng(seed)
        ids = rng.choice(len(a), min(sample_size, len(a)), replace=False)
        result['silhouette_sample_count'] = len(ids)
        if 2 <= len(np.unique(y[ids])) < len(ids):
            result['silhouette'] = float(silhouette_score(a[ids], y[ids], metric='euclidean'))
        else:
            result['metric_reason'] = 'Silhouette sample has invalid cluster count'
    else:
        result['metric_reason'] = 'Assigned sample cluster count must be between 2 and n-1'
    known = np.array([r.get('dataset') == 'esconv' and r.get('strategy') is not None for r in rows]) & mask
    result['strategy_sample_count'] = int(known.sum())
    for name in ('strategy_nmi', 'strategy_ari', 'strategy_purity'):
        result[name] = np.nan
    if known.any():
        truth = np.array([str(r.get('strategy')) for r in rows])[known]
        pred = labels[known]
        result['strategy_nmi'] = float(normalized_mutual_info_score(truth, pred))
        result['strategy_ari'] = float(adjusted_rand_score(truth, pred))
        result['strategy_purity'] = sum(max(Counter(truth[pred == c]).values()) for c in np.unique(pred))/len(pred)
    return result, counts

"""
cluster_metrics.py
    ├─ silhouette
    ├─ Davies-Bouldin
    ├─ NMI
    ├─ ARI
    └─ purity
"""

import numpy as np
from collections import Counter

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    adjusted_rand_score,
)

def compute_silhouette(
    X: np.ndarray,
    cluster_ids: np.ndarray
) -> float:

    return silhouette_score(
        X,
        cluster_ids
    )

def compute_davies_bouldin(
    X: np.ndarray,
    cluster_ids: np.ndarray
) -> float:

    return davies_bouldin_score(
        X,
        cluster_ids
    )

def compute_nmi(
    true_labels,
    cluster_ids
) -> float:

    return normalized_mutual_info_score(
        true_labels,
        cluster_ids
    )

def compute_ari(
    true_labels,
    cluster_ids
) -> float:

    return adjusted_rand_score(
        true_labels,
        cluster_ids
    )

def compute_purity(
    true_labels,
    cluster_ids
) -> float:

    true_labels = np.asarray(true_labels)
    cluster_ids = np.asarray(cluster_ids)

    total_correct = 0

    for cluster_id in np.unique(cluster_ids):

        mask = cluster_ids == cluster_id

        labels_in_cluster = true_labels[mask]

        counts = Counter(labels_in_cluster)

        majority_count = max(
            counts.values()
        )

        total_correct += majority_count

    return total_correct / len(cluster_ids)

def compute_cluster_sizes(
    cluster_ids
) -> dict:
    counts = Counter(cluster_ids)

    sizes = np.array(
        list(counts.values())
    )

    return {
        "min_cluster_size": int(sizes.min()),
        "max_cluster_size": int(sizes.max()),
        "mean_cluster_size": float(sizes.mean()),
        "std_cluster_size": float(sizes.std()),
        "cluster_sizes": dict(sorted(counts.items())),
    }

def evaluate_clustering(
    X: np.ndarray,
    cluster_ids: np.ndarray,
    true_labels=None
) -> dict:

    results = {
        "silhouette": compute_silhouette(
            X,
            cluster_ids
        ),

        "davies_bouldin": compute_davies_bouldin(
            X,
            cluster_ids
        ),
    }

    size_stats = compute_cluster_sizes(cluster_ids)

    results.update(size_stats)

    if true_labels is not None:
        results["nmi"] = compute_nmi(
            true_labels,
            cluster_ids
        )

        results["ari"] = compute_ari(
            true_labels,
            cluster_ids
        )

        results["purity"] = compute_purity(
            true_labels,
            cluster_ids
        )


    return results
"""
representation_metrics.py

Representation-level evaluation for R3.

This module does NOT fit K-Means.
It evaluates the geometry of an embedding space directly from:

    X           : [N, D] embedding matrix
    true_labels : [N] strategy labels

Recommended use inside cluster_experiment.py:

    from dialogue_policy.data.r3.representation_metrics import (
        evaluate_representation,
        print_representation_metrics,
    )

    rep_metrics = evaluate_representation(
        X_train,
        strategy_train,
        knn_k=5,
    )

    print_representation_metrics(rep_metrics)

Metrics
-------
1. same_strategy_cosine
2. different_strategy_cosine
3. cosine_gap
4. knn_same_strategy_ratio
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize


def _validate_inputs(X: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X)
    labels = np.asarray(labels)

    if X.ndim != 2:
        raise ValueError(f"X must be 2D [N, D], got shape={X.shape}")

    if labels.ndim != 1:
        labels = labels.reshape(-1)

    if len(X) != len(labels):
        raise ValueError(
            "X and labels must contain the same number of samples: "
            f"{len(X)} != {len(labels)}"
        )

    if len(X) < 2:
        raise ValueError("At least two samples are required.")

    return X, labels


def cosine_group_statistics(
    X: np.ndarray,
    labels: np.ndarray,
    chunk_size: int = 512,
) -> dict[str, float | int]:
    """
    Exact mean cosine similarity for same-strategy and different-strategy pairs.
    Full NxN matrix is not kept in memory.
    """

    X, labels = _validate_inputs(X, labels)

    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    X_norm = normalize(X, norm="l2", axis=1).astype(np.float32, copy=False)
    n_samples = len(X_norm)

    same_sum = 0.0
    same_count = 0
    different_sum = 0.0
    different_count = 0

    all_indices = np.arange(n_samples)

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        X_chunk = X_norm[start:end]

        similarities = X_chunk @ X_norm.T
        chunk_labels = labels[start:end]

        same_mask = chunk_labels[:, None] == labels[None, :]

        chunk_indices = np.arange(start, end)
        self_mask = chunk_indices[:, None] == all_indices[None, :]
        same_mask &= ~self_mask

        different_mask = chunk_labels[:, None] != labels[None, :]

        same_values = similarities[same_mask]
        different_values = similarities[different_mask]

        same_sum += float(same_values.sum(dtype=np.float64))
        same_count += int(same_values.size)
        different_sum += float(different_values.sum(dtype=np.float64))
        different_count += int(different_values.size)

    if same_count == 0:
        raise ValueError("No same-strategy pairs found.")
    if different_count == 0:
        raise ValueError("No different-strategy pairs found.")

    same_mean = same_sum / same_count
    different_mean = different_sum / different_count

    return {
        "same_strategy_cosine": same_mean,
        "different_strategy_cosine": different_mean,
        "cosine_gap": same_mean - different_mean,
        "same_pair_count": same_count,
        "different_pair_count": different_count,
    }


def knn_strategy_consistency(
    X: np.ndarray,
    labels: np.ndarray,
    k: int = 5,
) -> dict[str, float | int]:
    """
    Mean fraction of same-strategy samples among each sample's k nearest
    neighbors in cosine space.
    """

    X, labels = _validate_inputs(X, labels)

    if k <= 0:
        raise ValueError("k must be > 0")
    if k >= len(X):
        raise ValueError(f"k={k} must be smaller than number of samples={len(X)}")

    X_norm = normalize(X, norm="l2", axis=1).astype(np.float32, copy=False)

    neighbors = NearestNeighbors(
        n_neighbors=k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    neighbors.fit(X_norm)

    _, indices = neighbors.kneighbors(X_norm, return_distance=True)

    neighbor_indices = indices[:, 1:]
    neighbor_labels = labels[neighbor_indices]
    same_neighbor_mask = neighbor_labels == labels[:, None]
    per_sample_ratio = same_neighbor_mask.mean(axis=1)

    return {
        "knn_k": k,
        "knn_same_strategy_ratio": float(per_sample_ratio.mean()),
        "knn_same_strategy_std": float(per_sample_ratio.std()),
    }


def evaluate_representation(
    X: np.ndarray,
    labels: np.ndarray,
    knn_k: int = 5,
    chunk_size: int = 512,
) -> dict[str, float | int]:
    """Run all R3 representation metrics. No K-Means is fitted here."""

    geometry = cosine_group_statistics(
        X=X,
        labels=labels,
        chunk_size=chunk_size,
    )

    local = knn_strategy_consistency(
        X=X,
        labels=labels,
        k=knn_k,
    )

    return {**geometry, **local}


def print_representation_metrics(metrics: dict[str, float | int]) -> None:
    print("\n===== REPRESENTATION METRICS =====")
    print(
        "Same-strategy cosine      : "
        f"{metrics['same_strategy_cosine']:.4f}"
    )
    print(
        "Different-strategy cosine : "
        f"{metrics['different_strategy_cosine']:.4f}"
    )
    print(
        "Cosine gap                : "
        f"{metrics['cosine_gap']:.4f}"
    )
    print(
        f"{metrics['knn_k']}-NN same-strategy ratio   : "
        f"{metrics['knn_same_strategy_ratio']:.4f}"
    )
    print(
        f"{metrics['knn_k']}-NN ratio std             : "
        f"{metrics['knn_same_strategy_std']:.4f}"
    )


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    labels = np.array([0] * 10 + [1] * 10 + [2] * 10)
    centers = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])

    X = np.vstack([
        centers[label] + rng.normal(0.0, 0.10, size=3)
        for label in labels
    ]).astype(np.float32)

    metrics = evaluate_representation(X, labels, knn_k=5, chunk_size=16)
    print_representation_metrics(metrics)

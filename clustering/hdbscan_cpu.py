"""Exact CPU neighbor queries for HDBSCAN's high-dimensional prediction cache.

Clustering/MST and approximate_predict stay in hdbscan. Only the exact
Euclidean neighbor engine used by PredictionData changes. Pin/test the
hdbscan version when upgrading, because PredictionData is an extension API.
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from hdbscan import HDBSCAN
from hdbscan.prediction import PredictionData


class ExactBruteQuery:
    def __init__(self, data, metric='euclidean', **kwargs):
        self.data = np.asarray(data, dtype=np.float64)
        self.neighbors = NearestNeighbors(algorithm='brute', metric=metric,
                                         metric_params=kwargs or None, n_jobs=1).fit(self.data)

    def query(self, points, k=1, **kwargs):
        # Explicit X includes self when querying training points, as KDTree does.
        points = np.asarray(points, dtype=np.float64)
        distances, indices = self.neighbors.kneighbors(points, n_neighbors=k, return_distance=True)
        # Direct subtraction avoids cancellation for near-identical embeddings.
        # Batch recomputation bounds temporary memory to 512*k*D doubles.
        for start in range(0, len(points), 512):
            selected = indices[start:start + 512]
            delta = self.data[selected] - points[start:start + 512, None, :]
            distances[start:start + 512] = np.sqrt(np.einsum('ijk,ijk->ij', delta, delta))
        order = np.argsort(distances, axis=1, kind='stable')
        return np.take_along_axis(distances, order, axis=1), np.take_along_axis(indices, order, axis=1)


class ExactBrutePredictionData(PredictionData):
    _tree_type_map = {'kdtree': ExactBruteQuery}


class ExactBruteHDBSCAN(HDBSCAN):
    def generate_prediction_data(self):
        if self.metric != 'euclidean' or not self._all_finite:
            return super().generate_prediction_data()
        self._prediction_data = ExactBrutePredictionData(
            self._raw_data, self.condensed_tree_, self.min_samples or self.min_cluster_size,
            tree_type='kdtree', metric=self.metric, **self._metric_kwargs)

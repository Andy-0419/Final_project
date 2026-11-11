"""CPU estimators. A future accelerator must be a separate explicit backend."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


def make_model(algorithm, params, seed, cache_dir=None):
    if algorithm == 'kmeans':
        return KMeans(n_clusters=params['k'], random_state=seed, n_init=10, max_iter=300, algorithm='lloyd')
    if algorithm == 'gmm':
        return GaussianMixture(n_components=params['k'], covariance_type=params['covariance_type'],
                               random_state=seed, reg_covar=1e-6, n_init=1, max_iter=100, tol=1e-3)
    if algorithm == 'hdbscan':
        import hdbscan
        params = dict(params)
        backend = params.pop('neighbor_backend', 'kdtree')
        model_type = hdbscan.HDBSCAN
        if backend == 'brute':
            from .hdbscan_cpu import ExactBruteHDBSCAN
            model_type = ExactBruteHDBSCAN
        return model_type(**params, metric='euclidean', prediction_data=True,
                               cluster_selection_method='eom',
                               memory=str(cache_dir) if cache_dir else joblib_memory())
    raise ValueError(algorithm)


def joblib_memory():
    from joblib import Memory
    return Memory(location=None, verbose=0)


def assign(model, algorithm, x, training=False):
    extras = {}
    if algorithm == 'hdbscan':
        if training:
            labels, strength = model.labels_, model.probabilities_
        elif not np.any(model.labels_ >= 0):
            labels, strength = np.full(len(x), -1), np.zeros(len(x))
        else:
            from hdbscan import approximate_predict
            labels, strength = approximate_predict(model, x)
        extras['membership_strength'] = strength
    else:
        labels = model.predict(x)
        if algorithm == 'gmm':
            p = model.predict_proba(x)
            extras = {'probabilities': p, 'max_probability': p.max(axis=1),
                      'entropy': -(p * np.log(np.maximum(p, np.finfo(p.dtype).tiny))).sum(axis=1)}
    return np.asarray(labels), extras

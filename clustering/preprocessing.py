from sklearn.decomposition import PCA


def preprocess(x, split, dimension, seed):
    if dimension is None:
        return x, None
    if not 1 <= dimension <= min((split == 'train').sum(), x.shape[1]):
        raise ValueError('Invalid PCA dimension')
    model = PCA(n_components=dimension, random_state=seed, svd_solver='randomized')
    model.fit(x[split == 'train'])
    return model.transform(x), model

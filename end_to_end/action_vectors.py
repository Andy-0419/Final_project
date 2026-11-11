"""Explicit Action input variants; raw Bank is never changed."""
import hashlib
import json
import numpy as np
from .config import DEFAULT_MEDOID_MANIFEST, DEFAULT_MEDOID_VECTORS, resolve


def digest(path):
    return hashlib.sha256(resolve(path).read_bytes()).hexdigest()


def select_vectors(raw, mode, raw_path):
    if mode == 'raw':
        return raw
    if mode == 'normalized':
        norms = np.linalg.norm(raw,axis=1,keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms<=0):
            raise ValueError('Cannot L2-normalize a zero/non-finite centroid')
        result = (raw/norms).astype(np.float32)
    elif mode == 'medoid':
        proof = json.loads(resolve(DEFAULT_MEDOID_MANIFEST).read_text(encoding='utf-8'))
        if (proof['raw_centroid_sha256'] != digest(raw_path)
                or proof['vector_sha256'] != digest(DEFAULT_MEDOID_VECTORS)
                or proof['action_ids'] != list(range(16))
                or proof['source_split'] != 'train'
                or proof['alignment_verified'] is not True):
            raise ValueError('Medoid provenance, order, or Train alignment verification failed')
        result = np.load(resolve(DEFAULT_MEDOID_VECTORS),allow_pickle=False)
    else:
        raise ValueError('action_mode must be raw, normalized, or medoid')
    if result.shape != (16,384) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise ValueError('Invalid selected Action vectors')
    result.setflags(write=False)
    return result

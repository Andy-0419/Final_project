"""Keyed embedding alignment and leakage checks, without predictor imports."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def key(row):
    return '|'.join(str(row[k]) for k in ('dataset', 'source_dataset', 'conv_id', 'turn_id'))


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return {'path': str(Path(path).resolve()), 'sha256': h.hexdigest()}


def load_data(embedding_path, metadata_path, duplicate_policy='error'):
    with np.load(embedding_path, allow_pickle=False) as data:
        keys = data['keys'].astype(str)
        x = data['embeddings'].astype(np.float32)
    if x.ndim != 2 or keys.ndim != 1 or len(x) != len(keys) or not np.isfinite(x).all():
        raise ValueError('Invalid embedding matrix/keys')
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate embedding keys')
    rows = {}
    conversations = defaultdict(set)
    triples = defaultdict(set)
    for line in Path(metadata_path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('split') == 'excluded':
            continue
        k = key(r)
        if k in rows:
            raise ValueError('Duplicate metadata key: ' + k)
        if r['split'] not in ('train', 'val', 'test'):
            raise ValueError('Noncanonical split: ' + r['split'])
        if not r.get('agent_response', '').strip():
            raise ValueError('Empty response: ' + k)
        rows[k] = r
        conversations[(r['source_dataset'], str(r['conv_id']))].add(r['split'])
        triple = tuple(' '.join(str(r.get(v, '')).lower().split()) for v in
                       ('current_user', 'agent_response', 'next_user'))
        triples[triple].add(r['split'])
    if set(keys) != set(rows):
        raise ValueError(f'Key sets differ: missing embeddings={len(set(rows)-set(keys))}, missing metadata={len(set(keys)-set(rows))}')
    leaks = [c for c, splits in conversations.items() if len(splits) > 1]
    if leaks:
        raise ValueError(f'Cross-split conversations: {len(leaks)}; examples={leaks[:5]}')
    triple_leaks = sum(len(s) > 1 for s in triples.values())
    if triple_leaks and duplicate_policy == 'error':
        raise ValueError(f'Cross-split duplicate interaction triples: {triple_leaks}')
    aligned = [rows[k] for k in keys]
    removed = 0
    for i, r in enumerate(aligned):
        r['_embedding_row_index'] = i
    if triple_leaks and duplicate_policy == 'exclude':
        keep = np.array([len(triples[tuple(' '.join(str(r.get(v, '')).lower().split()) for v in
                         ('current_user', 'agent_response', 'next_user'))]) == 1 for r in aligned])
        removed = int((~keep).sum())
        x, keys = x[keep], keys[keep]
        aligned = [r for r, ok in zip(aligned, keep) if ok]
    split = np.array([r['split'] for r in aligned])
    if not all(np.any(split == s) for s in ('train', 'val', 'test')):
        raise ValueError('All three splits must exist')
    norms = np.linalg.norm(x, axis=1)
    manifest = {'embedding': fingerprint(embedding_path), 'metadata': fingerprint(metadata_path),
                'shape': list(x.shape), 'split_counts': dict(Counter(split.tolist())),
                'norm_min': float(norms.min()), 'norm_max': float(norms.max()),
                'alignment': 'Exact unique key-set equality; metadata reordered to NPZ keys',
                'cross_split_conversations': 0, 'cross_split_duplicate_triples_found': triple_leaks,
                'duplicate_policy': duplicate_policy, 'excluded_duplicate_rows': removed,
                'cross_split_duplicate_triples_remaining': 0}
    return x, keys, aligned, split, manifest

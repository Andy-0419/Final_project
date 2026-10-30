"""Canonical integrated splits; parsers retain their source split names.

EmoWOZ's official loader maps data-split.json/dev to validation:
https://huggingface.co/datasets/hhu-dsml/emowoz/blob/main/emowoz.py
Unknown names, None and the explicit excluded sentinel remain unchanged.
"""
from __future__ import annotations

SPLIT_MAPPING = {
    'train': 'train', 'val': 'val', 'validation': 'val',
    'dev': 'val', 'test': 'test',
}


def normalize_split(split):
    return SPLIT_MAPPING.get(split, split)


def normalize_record_split(row):
    """Return a copy only if changed; preserve source provenance and all labels."""
    original = row.get('split')
    canonical = normalize_split(original)
    if canonical == original:
        return row
    metadata = row.get('metadata')
    if not isinstance(metadata, dict):
        raise ValueError('Split normalization requires dictionary metadata')
    if 'original_split' in metadata and metadata['original_split'] != original:
        raise ValueError('Conflicting metadata.original_split')
    return {**row, 'split': canonical,
            'metadata': {**metadata, 'original_split': original}}

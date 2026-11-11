"""Frozen Action Bank → existing Reaction Predictor inference."""
import os

os.environ.setdefault('KERAS_BACKEND', 'torch')
if os.environ['KERAS_BACKEND'] != 'torch':
    raise RuntimeError('Set KERAS_BACKEND=torch before importing end_to_end.')

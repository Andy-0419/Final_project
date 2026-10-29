"""Read integrated Reaction JSONL and batch precomputed frozen embeddings.

Embedding files (.npz) MUST contain:
  keys: string sample IDs, format "dataset|source_dataset|conv_id|turn_id"
  embeddings: float32 array [N, D], in the same order as keys.

Use separate NPZ files for context and each action representation (R0/R3/R4).
Produce these files with the existing encoders in a later extraction step.
No imports from dataset/ are needed here.
"""
from pathlib import Path
import json
import numpy as np
import keras

TASKS = ("expansion", "question", "termination", "engagement", "valence")
CLASS_TASKS = {"engagement", "valence"}


def sample_key(row):
    return "|".join(str(row[k]) for k in ("dataset", "source_dataset", "conv_id", "turn_id"))


def load_embeddings(path):
    with np.load(path, allow_pickle=False) as data:
        keys = data["keys"].astype(str)
        embeddings = data["embeddings"].astype(np.float32)
    if embeddings.ndim != 2 or len(keys) != len(embeddings):
        raise ValueError(f"Invalid embedding file: {path}")
    if len(set(keys.tolist())) != len(keys):
        raise ValueError(f"Duplicate sample keys in {path}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite embeddings in {path}")
    return dict(zip(keys.tolist(), embeddings))


def load_reactions(path, *, split):
    """Load a single split; excludes rows with other split values."""
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train/val/test")
    rows, seen = [], set()
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != split:
                continue
            key = sample_key(row)
            if key in seen:
                raise ValueError(f"Duplicate sample key: {key}")
            seen.add(key)
            if row["context"][-1] != {"role": "user", "text": row["current_user"]}:
                raise ValueError(f"Context/current_user mismatch: {key}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows for split={split}")
    return rows


def parse_targets(row):
    """Return per-task label/mask, replacing masked values with safe dummy zeros.

    NOTE: Assumes 3-class IDs are already 0,1,2. Verify reaction/schema.py
    and reaction_analyzer.py before running on the actual dataset.
    """
    by_name = {t["name"]: t for t in row["targets"]}
    labels, masks = {}, {}
    for name in TASKS:
        t = by_name[name]
        valid = bool(t["mask"])
        value = t.get("value") if valid else 0
        if valid and value is None:
            raise ValueError(f"Valid target has no value: {name} in {sample_key(row)}")
        if name in CLASS_TASKS:
            label = int(value)
            if valid and label not in (0, 1, 2):
                raise ValueError(f"Expected class 0..2 for {name}, got {label}")
        elif name in ("question", "termination"):
            label = float(value)
            if valid and label not in (0., 1.):
                raise ValueError(f"Expected binary 0/1 for {name}, got {label}")
        else:
            label = float(value)
        if valid and not np.isfinite(label):
            raise ValueError(f"Non-finite label: {name}")
        labels[name] = label
        masks[name] = valid
    return labels, masks


class ReactionBatch(keras.utils.PyDataset):
    """Keras-compatible indexed batches; output (inputs, targets, masks).

    Masks are provided separately. A future custom train_step should call
    multitask_loss(targets, model(inputs), masks); do NOT pass masks as
    conventional Keras sample_weight without adapting the reduction logic.
    """
    def __init__(self, rows, context_embeddings, action_embeddings=None,
                 *, batch_size=64, shuffle=False, seed=42, **kwargs):
        super().__init__(**kwargs)
        self.rows = rows
        self.context_embeddings = context_embeddings
        self.action_embeddings = action_embeddings
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.indices = np.arange(len(rows))
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        # Fail fast if embeddings are missing, rather than silently dropping rows.
        for row in rows:
            key = sample_key(row)
            if key not in context_embeddings:
                raise KeyError(f"Missing context embedding: {key}")
            if action_embeddings is not None and key not in action_embeddings:
                raise KeyError(f"Missing action embedding: {key}")
        self.on_epoch_end()

    def __len__(self):
        return (len(self.rows) + self.batch_size - 1) // self.batch_size

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.indices)

    def __getitem__(self, index):
        ids = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
        selected = [self.rows[int(i)] for i in ids]
        keys = [sample_key(r) for r in selected]
        inputs = {"context": np.stack([self.context_embeddings[k] for k in keys])}
        if self.action_embeddings is not None:
            inputs["action"] = np.stack([self.action_embeddings[k] for k in keys])
        parsed = [parse_targets(r) for r in selected]
        labels = {}
        masks = {}
        for name in TASKS:
            dtype = np.int32 if name in CLASS_TASKS else np.float32
            labels[name] = np.asarray([p[0][name] for p in parsed], dtype=dtype)
            masks[name] = np.asarray([p[1][name] for p in parsed], dtype=np.float32)
            if name not in CLASS_TASKS:
                labels[name] = labels[name][:, None]
        return inputs, labels, masks

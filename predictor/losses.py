"""Masked, per-target multi-task losses for Keras 3 tensors.

No confidence weighting in this initial version. Losses are normalized by the
number of valid labels for each task, not the batch size.
"""
import keras
from keras import ops

TASKS = ("expansion", "question", "termination", "engagement", "valence")
DEFAULT_WEIGHTS = {name: 1.0 for name in TASKS}


def masked_task_loss(name, y_true, logits, mask, *, expansion_loss="huber"):
    """Return (scalar mean loss, valid count). Masked labels can be dummy 0s.

    y_true shape: [B,1] for regression/binary; [B] for 3-class targets.
    logits shape: [B,1] or [B,3]. mask shape: [B].
    """
    if name not in TASKS:
        raise KeyError(name)
    valid = ops.cast(ops.reshape(mask, (-1,)), "float32")
    if name == "expansion":
        true = ops.cast(ops.reshape(y_true, (-1,)), "float32")
        pred = ops.reshape(logits, (-1,))
        error = pred - true
        if expansion_loss == "mse":
            per_sample = ops.square(error)
        elif expansion_loss == "huber":
            abs_err = ops.abs(error)
            per_sample = ops.where(abs_err <= 1.0, 0.5 * ops.square(error), abs_err - 0.5)
        else:
            raise ValueError("expansion_loss must be 'huber' or 'mse'")
    elif name in ("question", "termination"):
        true = ops.cast(ops.reshape(y_true, (-1,)), "float32")
        pred = ops.reshape(logits, (-1,))
        per_sample = keras.losses.binary_crossentropy(true, pred, from_logits=True)
    else:
        true = ops.cast(ops.reshape(y_true, (-1,)), "int32")
        per_sample = keras.losses.sparse_categorical_crossentropy(true, logits, from_logits=True)
    count = ops.sum(valid)
    return ops.sum(per_sample * valid) / ops.maximum(count, 1.0), count


def multitask_loss(y_true: dict, logits: dict, masks: dict,
                   weights: dict | None = None, *, expansion_loss="huber"):
    """Return (weighted scalar, per-task losses, per-task valid counts).

    Tasks with no valid labels contribute zero. The total is a weighted sum
    (not renormalized by the number of active tasks).
    """
    weights = DEFAULT_WEIGHTS if weights is None else weights
    total = None
    losses, counts = {}, {}
    for name in TASKS:
        value, count = masked_task_loss(name, y_true[name], logits[name], masks[name],
                                        expansion_loss=expansion_loss)
        losses[name], counts[name] = value, count
        weighted = float(weights[name]) * value
        total = weighted if total is None else total + weighted
    return total, losses, counts

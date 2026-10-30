"""Keras 3 multi-task Residual MLP. Encoder embeddings are computed externally.

Set KERAS_BACKEND=torch (or tensorflow/jax if installed) before importing keras.
$env:KERAS_BACKEND = "torch"
"""
from dataclasses import dataclass
import keras
from keras import layers

TASK_DIMS = {"expansion": 1, "question": 1, "termination": 1,
             "engagement": 3, "valence": 3}


@dataclass(frozen=True)
class PredictorConfig:
    context_dim: int = 384
    action_dim: int = 384
    d_model: int = 256
    d_ff: int = 512
    num_blocks: int = 1
    dropout: float = 0.1


def residual_block(x, cfg: PredictorConfig, index: int):
    """Pre-LN residual FFN: x + Dropout(Dense(GELU(Dense(LN(x)))))."""
    residual = x
    h = layers.LayerNormalization(name=f"block_{index}_ln")(x)
    h = layers.Dense(cfg.d_ff, activation="gelu", name=f"block_{index}_expand")(h)
    h = layers.Dropout(cfg.dropout, name=f"block_{index}_inner_dropout")(h)
    h = layers.Dense(cfg.d_model, name=f"block_{index}_contract")(h)
    h = layers.Dropout(cfg.dropout, name=f"block_{index}_outer_dropout")(h)
    return layers.Add(name=f"block_{index}_residual")([residual, h])


def build_predictor(cfg: PredictorConfig, *, context_only: bool = False) -> keras.Model:
    if cfg.num_blocks < 1 or cfg.d_model < 1 or cfg.d_ff < 1:
        raise ValueError("num_blocks, d_model and d_ff must be positive")
    if not 0 <= cfg.dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    context = keras.Input(shape=(cfg.context_dim,), name="context")
    if context_only:
        inputs = {"context": context}
        features = context
    else:
        action = keras.Input(shape=(cfg.action_dim,), name="action")
        inputs = {"context": context, "action": action}
        features = layers.Concatenate(name="context_action_concat")([context, action])
    x = layers.Dense(cfg.d_model, name="input_projection")(features)
    for i in range(cfg.num_blocks):
        x = residual_block(x, cfg, i + 1)
    x = layers.LayerNormalization(name="final_norm")(x)
    # Raw logits: apply sigmoid/softmax only at inference, never before loss.
    outputs = {name: layers.Dense(dim, name=name)(x)
               for name, dim in TASK_DIMS.items()}
    return keras.Model(inputs=inputs, outputs=outputs, name="reaction_predictor")

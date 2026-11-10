"""Phase C architecture ablations; original model.py is left unchanged.

The GELU/LayerNorm/pre path reuses the original residual block exactly.
All variants retain the final normalization and raw-logit output dictionary.
"""
from __future__ import annotations

from dataclasses import dataclass
import keras
from keras import layers
from .model import TASK_DIMS, residual_block as baseline_residual_block


@dataclass(frozen=True)
class PredictorConfig:
    context_dim: int = 384
    action_dim: int = 384
    hidden_dim: int = 256
    ffn_dim: int | None = None
    num_blocks: int = 4
    dropout: float = 0.1
    activation: str = 'gelu'
    norm_type: str = 'layernorm'
    norm_position: str = 'pre'

    def __post_init__(self):
        if self.ffn_dim is None:
            object.__setattr__(self, 'ffn_dim', self.hidden_dim * 2)

    @property
    def d_model(self):
        return self.hidden_dim

    @property
    def d_ff(self):
        return self.ffn_dim


def _norm(cfg, name):
    if cfg.norm_type == 'layernorm':
        return layers.LayerNormalization(name=name)
    # Keras' native implementation: RMS scaling without mean centering/bias.
    return layers.RMSNormalization(epsilon=1e-3, name=name)


def residual_block(x, cfg: PredictorConfig, index: int):
    if (cfg.activation, cfg.norm_type, cfg.norm_position) == ('gelu', 'layernorm', 'pre'):
        return baseline_residual_block(x, cfg, index)
    residual = x
    norm = _norm(cfg, f'block_{index}_ln')
    h = norm(x) if cfg.norm_position == 'pre' else x
    if cfg.activation == 'gelu':
        h = layers.Dense(cfg.ffn_dim, activation='gelu', name=f'block_{index}_expand')(h)
    else:
        gate = layers.Dense(cfg.ffn_dim, activation='silu', name=f'block_{index}_gate')(h)
        value = layers.Dense(cfg.ffn_dim, name=f'block_{index}_value')(h)
        h = layers.Multiply(name=f'block_{index}_swiglu')([gate, value])
    h = layers.Dropout(cfg.dropout, name=f'block_{index}_inner_dropout')(h)
    h = layers.Dense(cfg.hidden_dim, name=f'block_{index}_contract')(h)
    h = layers.Dropout(cfg.dropout, name=f'block_{index}_outer_dropout')(h)
    x = layers.Add(name=f'block_{index}_residual')([residual, h])
    return norm(x) if cfg.norm_position == 'post' else x


def build_predictor(cfg: PredictorConfig, *, context_only=False) -> keras.Model:
    if cfg.num_blocks < 1 or cfg.hidden_dim < 1 or cfg.ffn_dim < 1 or cfg.context_dim < 1:
        raise ValueError('Block count and dimensions must be positive')
    if not context_only and cfg.action_dim < 1:
        raise ValueError('Action dimension must be positive for context/action models')
    if not 0 <= cfg.dropout < 1:
        raise ValueError('dropout must be in [0, 1)')
    for field, choices in (('activation', ('gelu', 'swiglu')),
                           ('norm_type', ('layernorm', 'rmsnorm')),
                           ('norm_position', ('pre', 'post'))):
        if getattr(cfg, field) not in choices:
            raise ValueError(f'{field} must be one of {choices}')
    context = keras.Input(shape=(cfg.context_dim,), name='context')
    inputs = {'context': context}
    features = context
    if not context_only:
        action = keras.Input(shape=(cfg.action_dim,), name='action')
        inputs['action'] = action
        features = layers.Concatenate(name='context_action_concat')([context, action])
    x = layers.Dense(cfg.hidden_dim, name='input_projection')(features)
    for index in range(1, cfg.num_blocks + 1):
        x = residual_block(x, cfg, index)
    x = _norm(cfg, 'final_norm')(x)
    outputs = {name: layers.Dense(dim, name=name)(x) for name, dim in TASK_DIMS.items()}
    return keras.Model(inputs=inputs, outputs=outputs, name='reaction_predictor')


def trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

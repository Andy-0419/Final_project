"""Explicit, validated heuristic weights (never automatically normalized)."""
from dataclasses import dataclass, field
import math
from types import MappingProxyType

WEIGHTS = MappingProxyType(dict(valence=.35, expansion=.30, termination=.20,
                                engagement=.10, question=.05))


@dataclass(frozen=True)
class RewardConfig:
    weights: object = field(default_factory=lambda: dict(WEIGHTS))

    def __post_init__(self):
        weights = dict(self.weights)
        if set(weights) != set(WEIGHTS):
            raise ValueError('Weights must cover exactly the five Predictor heads')
        if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in weights.values()):
            raise ValueError('Weights must be finite nonnegative numbers')
        if not math.isclose(sum(weights.values()),1.0,rel_tol=0,abs_tol=1e-12):
            raise ValueError('Weights must sum to 1.0; automatic normalization is disabled')
        object.__setattr__(self,'weights',MappingProxyType(weights))

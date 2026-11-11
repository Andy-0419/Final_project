"""Pure reaction-prediction reward calculations; no model loading."""
from .config import RewardConfig
from .scorer import score_actions

__all__ = ['RewardConfig', 'score_actions']

"""Dataset-independent reaction target interface.

Instantiate once, reusing loaded models for every sample::

    analyzer = ReactionAnalyzer.from_checkpoints(
        valence_checkpoint='dataset/data/models/valence/weighted/best.pt',
        engagement_checkpoint='dataset/data/models/engagement/engagement_e2_alpha_0p5_seed_2056_best.pt',
    )
    sample = analyzer.build_sample('esconv', 'conv_1', 3, 'Hello', 'I feel better')

The example paths are illustrative; supply actual checkpoint paths.
"""
from __future__ import annotations

from math import log
from pathlib import Path
from typing import Protocol

from dataset.reaction.schema import ReactionFeature, ReactionSample
from dataset.reaction.reaction_predictors import ValencePredictor, EngagementPredictor


class ReactionPredictor(Protocol):
    def predict(self, text: str) -> tuple[int, float]: ...


class ReactionAnalyzer:
    """Extract rule-based and optional learned targets from a user-turn pair.

    Unavailable learned targets are masked, never silently assigned a class.
    """

    TARGET_ORDER = ["expansion", "question", "termination", "valence", "engagement"]

    def __init__(
            self, valence_predictor: ReactionPredictor | None = None,
            engagement_predictor: ReactionPredictor | None = None
        ):
        self.valence_predictor = valence_predictor
        self.engagement_predictor = engagement_predictor

    @classmethod
    def from_checkpoints(cls, valence_checkpoint: str | Path | None = None,
                         engagement_checkpoint: str | Path | None = None,
                         device: str | None = None) -> 'ReactionAnalyzer':
        # Lazy import: rule-only use doesn't require torch/transformers.
        
        valence = (ValencePredictor(valence_checkpoint, device=device)
                   if valence_checkpoint is not None else None)
        engagement = (EngagementPredictor(engagement_checkpoint, device=device)
                      if engagement_checkpoint is not None else None)
        return cls(valence_predictor=valence, engagement_predictor=engagement)

    def analyze(self, current_user: str, next_user: str | None) -> list[ReactionFeature]:
        self._validate_input(current_user, next_user)
        expansion, expansion_mask = self._extract_expansion(current_user, next_user)
        question, question_mask = self._extract_question(next_user)
        termination, termination_mask = self._extract_termination(next_user)
        valence, valence_mask, valence_confidence = self._extract_valence(next_user)
        engagement, engagement_mask, engagement_confidence = self._extract_engagement(next_user)

        targets: list[ReactionFeature] = [
            self._make_feature('expansion', expansion, expansion_mask, 'deterministic',
                               1.0 if expansion_mask else None),
            self._make_feature('question', question, question_mask, 'rule_based',
                               1.0 if question_mask else None),
            self._make_feature('termination', termination, termination_mask, 'deterministic', 1.0),
            self._make_feature('valence', valence, valence_mask, 'model_inferred', valence_confidence),
            self._make_feature('engagement', engagement, engagement_mask, 'model_inferred', engagement_confidence),
        ]
        assert [target['name'] for target in targets] == self.TARGET_ORDER
        return targets

    def build_sample(self, dataset: str, conv_id: str, turn_id: str | int,
                     current_user: str, next_user: str | None) -> ReactionSample:
        return {'dataset': dataset, 'conv_id': str(conv_id), 'turn_id': str(turn_id),
                'targets': self.analyze(current_user, next_user)}

    @staticmethod
    def _make_feature(name: str, value: float | int | None, mask: bool,
                      source: str, confidence: float | None) -> ReactionFeature:
        return {'name': name, 'value': value, 'mask': mask, 'source': source,
                'confidence': confidence}  # type: ignore[typeddict-item]

    @staticmethod
    def _validate_input(current_user: str, next_user: str | None) -> None:
        if not isinstance(current_user, str):
            raise TypeError('current_user must be str')
        if next_user is not None and not isinstance(next_user, str):
            raise TypeError('next_user must be str or None')

    @staticmethod
    def _word_count(text: str) -> int:
        return len(text.split())

    def _extract_expansion(self, current_user: str, next_user: str | None) -> tuple[float | None, bool]:
        if next_user is None:
            return None, False
        
        return float(log(1 + self._word_count(next_user)) - log(1 + self._word_count(current_user))), True

    @staticmethod
    def _extract_question(next_user: str | None) -> tuple[int | None, bool]:
        if next_user is None:
            return None, False
        
        return int('?' in next_user), True

    @staticmethod
    def _extract_termination(next_user: str | None) -> tuple[int, bool]:
        return int(next_user is None), True

    def _extract_valence(self, next_user: str | None) -> tuple[int | None, bool, float | None]:
        return self._predict(self.valence_predictor, next_user)

    def _extract_engagement(self, next_user: str | None) -> tuple[int | None, bool, float | None]:
        return self._predict(self.engagement_predictor, next_user)

    @staticmethod
    def _predict(
        predictor: ReactionPredictor | None,
        text: str | None
    ) -> tuple[int | None, bool, float | None]:
        if predictor is None or text is None or not text.strip():
            return None, False, None
        
        label, confidence = predictor.predict(text)
        if label not in (0, 1, 2) or not 0 <= confidence <= 1:
            raise ValueError(f'Invalid model prediction: {label}, {confidence}')
        
        return int(label), True, float(confidence)

from math import log

from dataset.reaction.schema import ReactionFeature, ReactionSample


class ReactionAnalyzer:
    """Extract dataset-independent reaction targets from a user turn pair.

    v0 implements deterministic/rule-based targets only:
      - expansion
      - question
      - termination

    Learned targets (valence, self_disclosure) keep the same interface but
    remain masked until their analyzers are connected.
    """

    TARGET_ORDER = [
        "expansion",
        "question",
        "termination",
        "valence",
        "self_disclosure",
    ]

    def analyze(
        self,
        current_user: str,
        next_user: str | None,
    ) -> list[ReactionFeature]:
        """Return reaction targets in TARGET_ORDER."""
        self._validate_input(current_user, next_user)

        expansion, expansion_mask = self._extract_expansion(
            current_user,
            next_user,
        )
        question, question_mask = self._extract_question(next_user)
        termination, termination_mask = self._extract_termination(next_user)
        valence, valence_mask, valence_confidence = self._extract_valence(next_user)
        disclosure, disclosure_mask, disclosure_confidence = (
            self._extract_self_disclosure(next_user)
        )

        targets: list[ReactionFeature] = [
            self._make_feature(
                name="expansion",
                value=expansion,
                mask=expansion_mask,
                source="deterministic",
                confidence=1.0 if expansion_mask else None,
            ),
            self._make_feature(
                name="question",
                value=question,
                mask=question_mask,
                source="rule_based",
                confidence=1.0 if question_mask else None,
            ),
            self._make_feature(
                name="termination",
                value=termination,
                mask=termination_mask,
                source="deterministic",
                confidence=1.0,
            ),
            self._make_feature(
                name="valence",
                value=valence,
                mask=valence_mask,
                source="model_inferred",
                confidence=valence_confidence,
            ),
            self._make_feature(
                name="self_disclosure",
                value=disclosure,
                mask=disclosure_mask,
                source="model_inferred",
                confidence=disclosure_confidence,
            ),
        ]

        assert [target["name"] for target in targets] == self.TARGET_ORDER
        return targets

    def build_sample(
        self,
        dataset: str,
        conv_id: str,
        turn_id: str | int,
        current_user: str,
        next_user: str | None,
    ) -> ReactionSample:
        """Build one row for the standalone reaction-target dataset."""
        return {
            "dataset": dataset,
            "conv_id": str(conv_id),
            "turn_id": str(turn_id),
            "targets": self.analyze(current_user, next_user),
        }

    @staticmethod
    def _make_feature(
        name: str,
        value: float | int | None,
        mask: bool,
        source: str,
        confidence: float | None,
    ) -> ReactionFeature:
        return {
            "name": name,
            "value": value,
            "mask": mask,
            "source": source,  # type: ignore[typeddict-item]
            "confidence": confidence,
        }

    @staticmethod
    def _validate_input(current_user: str, next_user: str | None) -> None:
        if not isinstance(current_user, str):
            raise TypeError("current_user must be str")
        if next_user is not None and not isinstance(next_user, str):
            raise TypeError("next_user must be str or None")

    @staticmethod
    def _word_count(text: str) -> int:
        """Whitespace-based word count used by Reaction-v0."""
        return len(text.split())

    def _extract_expansion(
        self,
        current_user: str,
        next_user: str | None,
    ) -> tuple[float | None, bool]:
        if next_user is None:
            return None, False

        current_len = self._word_count(current_user)
        next_len = self._word_count(next_user)

        expansion = log(1 + next_len) - log(1 + current_len)
        return float(expansion), True

    @staticmethod
    def _extract_question(
        next_user: str | None,
    ) -> tuple[int | None, bool]:
        if next_user is None:
            return None, False

        # v0 operational definition: explicit question-mark presence.
        return int("?" in next_user), True

    @staticmethod
    def _extract_termination(
        next_user: str | None,
    ) -> tuple[int, bool]:
        # Termination is always observable once the dialogue structure is known.
        return int(next_user is None), True

    @staticmethod
    def _extract_valence(
        next_user: str | None,
    ) -> tuple[int | None, bool, float | None]:
        # TODO: connect a 3-class negative/neutral/positive analyzer.
        # Class mapping should be fixed when the learned analyzer is added.
        return None, False, None

    @staticmethod
    def _extract_self_disclosure(
        next_user: str | None,
    ) -> tuple[int | None, bool, float | None]:
        # TODO: connect a self-disclosure classifier/annotator.
        return None, False, None

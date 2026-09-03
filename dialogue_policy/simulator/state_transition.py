from copy import deepcopy

class StateTransition:

    BASE_QUESTION_ENGAGEMENT = 0.04                                     # 해당 값들은 초기 파이프라인 테스트 및 휴리스틱 초기값. 
    BASE_QUESTION_IRRITATION = 0.04                                     # 추후 캘리브레이션을 통해 값 조정
    BASE_QUESTION_COMFORT = 0.03                                        # 
    BASE_QUESTION_FATIGUE = 0.01

    CONSECUTIVE_QUESTION_MULTIPLIER = 1.5

    BASE_REFLECTION_TRUST = 0.03
    BASE_REFLECTION_COMFORT = 0.03

    BASE_VALIDATION_TRUST = 0.04
    BASE_VALIDATION_COMFORT = 0.04
    BASE_VALIDATION_IRRITATION_REDUCTION = 0.03

    BASE_SELF_DISCLOSURE_TRUST = 0.02
    BASE_SELF_DISCLOSURE_COMFORT = 0.02

    BASE_ADVICE_TRUST = 0.04
    BASE_ADVICE_IRRITATION = 0.05
    BASE_ADVICE_COMFORT = 0.03

    def update(
        self,
        current_state,
        persona,
        signals
    ):
        new_state = deepcopy(current_state)

        self._apply_question(
            new_state,
            persona,
            signals
        )

        self._apply_reflection(
            new_state,
            persona,
            signals
        )

        self._apply_validation(
            new_state,
            persona,
            signals
        )

        self._apply_advice(
            new_state,
            persona,
            signals
        )

        self._update_derived_states(
            new_state,
            persona
        )

        self._clip_state(new_state)

        return new_state

    def _apply_question(
        self,
        state,
        persona,
        signals
    ):
        if not signals.has_question:
            return

        q = persona.traits.question_receptivity

        question_pressure = min(
            signals.question_count,
            3
        )

        multiplier = 1.0

        if signals.consecutive_question_turn:
            multiplier *= (self.CONSECUTIVE_QUESTION_MULTIPLIER)

        pressure = question_pressure * multiplier

        state.engagement += (
            self.BASE_QUESTION_ENGAGEMENT * q
        )

        state.irritation += (
            self.BASE_QUESTION_IRRITATION * (1.0 - q) * pressure
        )

        state.comfort -= (
            self.BASE_QUESTION_COMFORT * (1.0 - q) * pressure
        )

        state.fatigue += (
            self.BASE_QUESTION_FATIGUE * pressure
        )

    def _apply_reflection(
        self,
        state,
        persona,
        signals
    ):
        if not signals.has_reflection:
            return

        warmth = persona.traits.social_warmth

        state.trust += (
            self.BASE_REFLECTION_TRUST * (0.5 + 0.5 * warmth)
        )

        state.comfort += (
            self.BASE_REFLECTION_COMFORT * (0.5 + 0.5 * warmth)
        )

    def _apply_validation(
        self,
        state,
        persona,
        signals
    ):
        if not signals.has_validation:
            return

        state.trust += self.BASE_VALIDATION_TRUST
        state.comfort += self.BASE_VALIDATION_COMFORT
        state.irritation -= self.BASE_VALIDATION_IRRITATION_REDUCTION

    def _apply_advice(
        self,
        state,
        persona,
        signals
    ):
        if not signals.has_advice:
            return

        a = persona.traits.advice_receptivity

        state.trust += (
            self.BASE_ADVICE_TRUST * a
        )

        state.irritation += (
            self.BASE_ADVICE_IRRITATION * (1.0 - a)
        )

        state.comfort += (
            self.BASE_ADVICE_COMFORT * (2.0 * a - 1.0)
        )


    def _update_derived_states(
        self,
        state,
        persona
    ):
        target_disclosure = (
            0.30 * state.trust
            + 0.30 * state.comfort
            + 0.20 * state.engagement
            + 0.20 * persona.traits.self_disclosure_tendency
            - 0.25 * state.irritation
        )

        state.disclosure_readiness += (
            target_disclosure - state.disclosure_readiness
        ) * 0.20

        target_continue = (
            0.35 * state.engagement
            + 0.25 * state.comfort
            + 0.15 * state.trust
            - 0.15 * state.irritation
            - 0.10 * state.fatigue
        )

        state.desire_to_continue += (
            target_continue - state.desire_to_continue
        ) * 0.20


    def _clip_state(self, state):

        fields = [
        "trust",
        "comfort",
        "engagement",
        "fatigue",
        "irritation",
        "disclosure_readiness",
        "desire_to_continue",
        ]

        for field in fields:

            value = getattr(state, field)

            setattr(
                state,
                field,
                max(0.0, min(1.0, value))
            )
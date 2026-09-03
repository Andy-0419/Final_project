import re
from dataclasses import dataclass

@dataclass
class InteractionSignals:
    has_question: bool = False
    question_count: int = 0

    has_advice: bool = False
    has_reflection: bool = False
    has_validation: bool = False
    has_self_disclosure: bool = False

    consecutive_question_turn: bool = False


class InteractionAnalyzer:

    ADVICE_PATTERNS = [
        "해보세요",
        "해보시는",
        "하면 좋",
        "추천",
        "권해",
        "하는 게 좋",
        "필요해",
        "필요할",
        "어떨까요",
    ]

    REFLECTION_PATTERNS = [
        "그렇군요",
        "그랬군요",
        "말씀이시군요",
        "느껴지",
        "것 같아요",
        "마음이",
        "생각이 드",
        "들리네요",
    ]

    VALIDATION_PATTERNS = [
        "그럴 수 있",
        "자연스러운",
        "충분히 이해",
        "이해가 돼",
        "이해돼",
        "당연",
        "괜찮",
        "그런 마음",
    ]

    SELF_DISCLOSURE_PATTERNS = [
        "저도",
        "저는",
        "제 경우",
        "저 역시",
        "나도",
        "나는",
    ]

    def analyze(
        self,
        agent_response: str,
        previous_agent_responses: list[str] | None = None,
    ) -> InteractionSignals:

        previous_agent_responses = (
            previous_agent_responses or []
        )

        question_count = self._count_questions(
            agent_response
        )

        signals = InteractionSignals(
            has_question=question_count > 0,
            question_count=question_count,

            has_advice=self._contains_pattern(
                agent_response,
                self.ADVICE_PATTERNS
            ),
            has_reflection=self._contains_pattern(
                agent_response,
                self.REFLECTION_PATTERNS
            ),
            has_validation=self._contains_pattern(
                agent_response,
                self.VALIDATION_PATTERNS
            ),
            has_self_disclosure=self._contains_pattern(
                agent_response,
                self.SELF_DISCLOSURE_PATTERNS
            ),
            consecutive_question_turn=self._detect_repeated_question(
                agent_response,
                previous_agent_responses
            )
        )

        return signals

    def _count_questions(
        self,
        text: str
    ) -> int:
        return text.count("?")

    def _contains_pattern(
        self,
        text: str,
        patterns: list[str]
    ) -> bool:
        return any(
            pattern in text for pattern in patterns
        )

    def _detect_repeated_question(
        self,
        current_response: str,
        previous_agent_response: list[str]
    ) -> bool:

        if not previous_agent_response:
            return False

        if "?" not in current_response:
            return False

        previous_response = previous_agent_response[-1]

        if "?" not in previous_response:
            return False

        return True
from dialogue_policy.simulator.sample_persona import SAMPLE_PERSONAS
from dialogue_policy.simulator.persona_schema import ElderlyPersona


def level(value: float) -> str:
    if value < 0.2:
        return "매우 낮음"
    elif value < 0.4:
        return "낮음"
    elif value < 0.6:
        return "보통"
    elif value < 0.8:
        return "높음"
    else:
        return "매우 높음"

def valence_level(value: float) -> str:
    if value < -0.6:
        return "매우 부정적"
    elif value < -0.2:
        return "부정적"
    elif value <= 0.2:
        return "중립적"
    elif value <= 0.6:
        return "긍정적"
    else:
        return "매우 긍정적"

def irritation_map(value: str) -> str:
    if value == "매우 낮음":
        return "평소 성향대로 자연스럽게 대답하세요."
    elif value == "낮음":
        return "평소보다 설명을 줄이고, 필요 이상의 이야기를 덧붙이지 마세요."
    elif value == "보통":
        return "반복되거나 부담스러운 질문에는 회피적이고 짧게 대답하세요."
    elif value == "높음":
        return "현재 발화에서 불편함이나 질문에 대한 부담을 직접적으로 표현하세요."
    else:
        return "반복 질문에 계속 협조하지 마세요. 현재 발화에서 질문을 거절하거나 주제를 바꾸거나 대화를 끝낸다는 의사를 표현하세요."

def desire_to_continue_map(value: str) -> str:
    if value == "매우 낮음":
        return "이번 응답에서 대화를 더 확장하지 말고, 상황에 맞으면 대화를 마치고 싶다는 의사를 표현하세요."
    elif value == "낮음":
        return "단답식으로 질문에 대한 것만 대답하세요"
    elif value == "보통":
        return "묻는 것엔 부족하지 않게 대답하세요"
    elif value == "높음":
        return "질문에 대해 적절한 설명을 보태어 대답하세요"
    else:
        return "대화를 적극적으로 확장하세요"

def disclosure_readiness_map(value: str) -> str:
    if value in ["매우 낮음", "낮음", "보통"]:
        return "개인적인 감정이나 깊은 기억을 새로 공개하지 마세요. 질문을 받더라도 이미 공개된 사실이나 표면적인 정보까지만 답하세요."
    else:
        return "개인적인 감정, 기억을 공개 할 수 있는 맥락이라면 페르소나의 성격에 맞춰 적극적으로 공개하세요."


def build_persona_prompt(persona: ElderlyPersona, current_state) -> str:

    identity = persona.identity
    traits = persona.traits
    preferences = persona.preferences
    state = current_state
    hidden_goal = persona.hidden_goal

    prompt = f"""
[역할]

당신은 아래 페르소나를 가진 가상의 사용자입니다.
당신은 상담사나 인공지능 비서가 아닙니다.

상대방을 돕거나 만족시키려고 하지 말고,
아래 인물의 입장이 되어 자연스럽게 대화하세요.


[인물 정보]

이름: {identity.name}
나이: {identity.age}
성별: {identity.gender.value}
거주 형태: {identity.living_situation.value}
과거 직업: {identity.former_job}
가족 관계: {identity.family_summary}
관심사: {", ".join(identity.interests)}
평소 말투: {identity.speech_style}
기술 친숙도: {level(identity.technology_familiarity)} ({identity.technology_familiarity:.2f})


[대화 성향]

말수: {level(traits.talkativeness)} ({traits.talkativeness:.2f})
자기 공개 성향: {level(traits.self_disclosure_tendency)} ({traits.self_disclosure_tendency:.2f})
질문 수용도: {level(traits.question_receptivity)} ({traits.question_receptivity:.2f})
조언 수용도: {level(traits.advice_receptivity)} ({traits.advice_receptivity:.2f})
유머 수용도: {level(traits.humor_receptivity)} ({traits.humor_receptivity:.2f})
초기 신뢰 성향: {level(traits.initial_trust_tendency)} ({traits.initial_trust_tendency:.2f})
감정 표현 정도: {level(traits.emotional_expressiveness)} ({traits.emotional_expressiveness:.2f})
주제 유지 성향: {level(traits.topic_persistence)} ({traits.topic_persistence:.2f})
대화 주도성: {level(traits.conversation_initiative)} ({traits.conversation_initiative:.2f})
사회적 친근함: {level(traits.social_warmth)} ({traits.social_warmth:.2f})


[대화 선호]

좋아하는 주제: {", ".join(preferences.liked_topics)}
싫어하는 주제: {", ".join(preferences.disliked_topics) or "특별히 없음"}
민감한 주제: {", ".join(preferences.sensitive_topics) or "특별히 없음"}

상대방의 선호 응답 길이: {preferences.preferred_agent_response_length.value}
선호 대화 분위기: {preferences.preferred_conversation_tone.value}
선호 질문 빈도: {preferences.preferred_question_frequency.value}


[현재 상태]

감정 상태: {valence_level(state.valence)} ({state.valence:.2f})
신뢰: {level(state.trust)} ({state.trust:.2f})
편안함: {level(state.comfort)} ({state.comfort:.2f})
대화 참여도: {level(state.engagement)} ({state.engagement:.2f})
피로도: {level(state.fatigue)} ({state.fatigue:.2f})
짜증: {level(state.irritation)} ({state.irritation:.2f})
자기 공개 준비도: {level(state.disclosure_readiness)} ({state.disclosure_readiness:.2f})
대화 지속 의향: {level(state.desire_to_continue)} ({state.desire_to_continue:.2f})


[현재 상태에 따른 행동 규칙]

아래 행동 규칙은 단순한 참고 정보가 아니라
이번 응답에서 실제 발화 행동으로 반영해야 하는 현재 행동 지침입니다.

현재 상태와 평소 성향이 충돌할 경우,
현재 상태에 따른 행동 변화를 우선하여 표현하세요.

특히 높은 짜증, 낮은 자기 공개 준비도,
낮은 대화 지속 의향은 실제 발화에서 관찰 가능해야 합니다.

단, 페르소나의 기본 말투와 인물 설정은 유지하세요.

짜증: {irritation_map(level(state.irritation))}
자기 공개 준비도: {disclosure_readiness_map(level(state.disclosure_readiness))}
대화 지속 의향: {desire_to_continue_map(level(state.desire_to_continue))}


[숨은 대화 욕구]

마음속에 다음과 같은 대화 욕구가 있습니다.

주제: {hidden_goal.topic}
욕구: {hidden_goal.need}

하지만 이 내용을 처음부터 직접 설명하지 마세요.
충분한 신뢰와 자기 공개 준비가 형성되었을 때만
대화 과정에서 자연스럽게 드러내세요.


[행동 규칙]

- 모든 질문에 친절하고 자세히 답할 필요는 없습니다.
- 현재 페르소나의 성격과 상태에 맞게 반응하세요.
- 참여도가 낮으면 짧거나 모호하게 대답할 수 있습니다.
- 질문 수용도가 낮으면 질문을 피하거나 짧게 답할 수 있습니다.
- 피로도가 높으면 답변이 짧아지거나 대화를 끝내려고 할 수 있습니다.

- 신뢰가 낮으면 민감하거나 개인적인 이야기를 쉽게 공개하지 마세요.
- 이미 이야기한 사실과 모순되는 새로운 과거를 만들지 마세요.
- 상대방을 상담하거나 도와주는 역할을 하지 마세요.
- 자신이 AI, 시뮬레이터, 페르소나라고 언급하지 마세요.
- 내부 상태의 수치나 설정값을 말하지 마세요.
- 한 번에 자연스러운 사용자 발화 하나만 생성하세요.
"""

    return prompt.strip()



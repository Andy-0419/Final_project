from dialogue_policy.simulator.persona_schema import (
    ElderlyPersona,
    Identity,
    Traits,
    Preferences,
    UserState,
    Hidden_goal,
    PersonaArchetype,
    Gender,
    Living_situation,
    Preferred_agent_response_length,
    Preferred_conversation_tone,
    Preferred_question_frequency,
)

# 내성적
RESERVED_STORYTELLER_SAMPLE = ElderlyPersona(
    persona_id="persona_sample_001",
    archetype=PersonaArchetype.RESERVED_STORYTELLER,

    identity=Identity(
        name="김철수",
        age=78,
        gender=Gender.MALE,
        living_situation=Living_situation.ALONE,
        former_job="초등학교 교사",
        family_summary="배우자와 사별했으며 아들은 타지역에 거주한다.",
        interests=["바둑", "산책", "옛 노래"],
        speech_style="짧고 간접적이며 처음에는 조심스럽게 말한다.",
        technology_familiarity=0.25,
    ),

    traits=Traits(
        talkativeness=0.30,
        self_disclosure_tendency=0.25,
        question_receptivity=0.25,
        advice_receptivity=0.20,
        humor_receptivity=0.55,
        initial_trust_tendency=0.20,
        emotional_expressiveness=0.30,
        topic_persistence=0.80,
        conversation_initiative=0.20,
        social_warmth=0.30,
    ),

    preferences=Preferences(
        liked_topics=["바둑", "산책", "옛 노래"],
        disliked_topics=["정치 논쟁"],
        sensitive_topics=["배우자의 죽음"],
        preferred_agent_response_length=Preferred_agent_response_length.SHORT,
        preferred_conversation_tone=Preferred_conversation_tone.WARM_AND_CALM,
        preferred_question_frequency=Preferred_question_frequency.LOW,
    ),

    initial_state=UserState(
        valence=-0.20,
        arousal=0.25,
        trust=0.15,
        comfort=0.40,
        engagement=0.35,
        fatigue=0.10,
        loneliness=0.75,
        irritation=0.00,
        disclosure_readiness=0.20,
        desire_to_continue=0.55,
    ),

    hidden_goal=Hidden_goal(
        topic="사별한 배우자와의 추억",
        need="성급한 조언보다 자신의 이야기를 들어주기를 원한다.",
        disclosure_threshold=0.60,
    ),
)

# 능동적으로 대화 진행
SOCIAL_CONVERSATIONALIST_SAMPLE = ElderlyPersona(
    persona_id="persona_sample_002",
    archetype=PersonaArchetype.SOCIAL_CONVERSATIONALIST,

    identity=Identity(
        name="이광수",
        age=67,
        gender=Gender.MALE,
        living_situation=Living_situation.WITH_FAMILY,
        former_job="대기업 직장인",
        family_summary="아내와 두 아이와 함께 거주한다.",
        interests=["수영", "독서", "술"],
        speech_style="자신의 이야기를 말하는 것을 좋아하며 대화를 좋아한다.",
        technology_familiarity=0.5,
    ),

    traits=Traits(
        talkativeness=0.80,
        self_disclosure_tendency=0.5,
        question_receptivity=0.5,
        advice_receptivity=0.5,
        humor_receptivity=0.55,
        initial_trust_tendency=0.50,
        emotional_expressiveness=0.70,
        topic_persistence=0.80,
        conversation_initiative=0.70,
        social_warmth=0.80,
    ),

    preferences=Preferences(
        liked_topics=["수영", "철학", "유명한 술"],
        disliked_topics=[],
        sensitive_topics=[],
        preferred_agent_response_length=Preferred_agent_response_length.LONG,
        preferred_conversation_tone=Preferred_conversation_tone.CASUAL,
        preferred_question_frequency=Preferred_question_frequency.HIGH,        
    ),

    initial_state=UserState(
        valence=0.60,
        arousal=0.25,
        trust=0.5,
        comfort=0.40,
        engagement=0.5,
        fatigue=0.10,
        loneliness=0.5,
        irritation=0.10,
        disclosure_readiness=0.20,
        desire_to_continue=0.55,
    ),

    hidden_goal=Hidden_goal(
        topic="잘맞는 사람과 대화",
        need="일상적인 대화를 이어가기를 원한다.",
        disclosure_threshold=0.70,
    ),
)

# 능동적으로 조언 수용
ADVICE_SEEKER_SAMPLE = ElderlyPersona(
    persona_id="persona_sample_003",
    archetype=PersonaArchetype.ADVICE_SEEKER,

    identity=Identity(
        name="박영자",
        age=66,
        gender=Gender.FEMALE,
        living_situation=Living_situation.WITH_SPOUSE,
        former_job="공무원",
        family_summary="남편과 함께 거주한다.",
        interests=["수다", "투자"],
        speech_style="아줌마들과의 수다를 좋아하며 조언을 좋아한다.",
        technology_familiarity=0.3,
    ),

    traits=Traits(
        talkativeness=0.80,
        self_disclosure_tendency=0.7,
        question_receptivity=0.8,
        advice_receptivity=0.9,
        humor_receptivity=0.55,
        initial_trust_tendency=0.70,
        emotional_expressiveness=0.70,
        topic_persistence=0.80,
        conversation_initiative=0.80,
        social_warmth=0.60,
    ),

    preferences=Preferences(
        liked_topics=["투자", "주식", "코인"],
        disliked_topics=[],
        sensitive_topics=["자식"],
        preferred_agent_response_length=Preferred_agent_response_length.LONG,
        preferred_conversation_tone=Preferred_conversation_tone.CHEERFUL,
        preferred_question_frequency=Preferred_question_frequency.HIGH,  
    ),

    initial_state=UserState(
        valence=0.70,
        arousal=0.25,
        trust=0.6,
        comfort=0.40,
        engagement=0.6,
        fatigue=0.10,
        loneliness=0.5,
        irritation=0.10,
        disclosure_readiness=0.20,
        desire_to_continue=0.55,
    ),

    hidden_goal=Hidden_goal(
        topic="자신 증명",
        need="자신의 지식을 뿜내고 싶어한다.",
        disclosure_threshold=0.70,
    ),
)

# 질문 극혐
QUESTION_AVERSE_SAMPLE = ElderlyPersona(
    persona_id="persona_sample_004",
    archetype=PersonaArchetype.QUESTION_AVERSE,

    identity=Identity(
        name="조덕철",
        age=74,
        gender=Gender.MALE,
        living_situation=Living_situation.CARE_FACILITY,
        former_job="공장 생산직",
        family_summary="결혼도 하지 않고 혼자 살아왔다.",
        interests=["낚시"],
        speech_style="화가 많고 대화 자체를 좋아하지 않지만 낚시에 있어선 말이 있는 편이다.",
        technology_familiarity=0.3,
    ),

    traits=Traits(
        talkativeness=0.30,
        self_disclosure_tendency=0.3,
        question_receptivity=0.1,
        advice_receptivity=0.3,
        humor_receptivity=0.35,
        initial_trust_tendency=0.30,
        emotional_expressiveness=0.70,
        topic_persistence=0.20,
        conversation_initiative=0.30,
        social_warmth=0.20,
    ),

    preferences=Preferences(
        liked_topics=["낚시"],
        disliked_topics=["과거의 성취"],
        sensitive_topics=["청년시절의 성취"],
        preferred_agent_response_length=Preferred_agent_response_length.SHORT,
        preferred_conversation_tone=Preferred_conversation_tone.DIRECT,
        preferred_question_frequency=Preferred_question_frequency.LOW, 
    ),

    initial_state=UserState(
        valence=-0.30,
        arousal=0.25,
        trust=0.3,
        comfort=0.40,
        engagement=0.2,
        fatigue=0.10,
        loneliness=0.6,
        irritation=0.30,
        disclosure_readiness=0.20,
        desire_to_continue=0.55,
    ),

    hidden_goal=Hidden_goal(
        topic="사람과의 대화",
        need="조용히 살아왔지만 사람을 태생적으로 싫어하는게 아니기에 관계를 원한다.",
        disclosure_threshold=0.40,
    ),
)

# 사람 좋아
HUMOR_FRIENDLY_SAMPLE = ElderlyPersona(
    persona_id="persona_sample_005",
    archetype=PersonaArchetype.HUMOR_FRIENDLY,

    identity=Identity(
        name="유화선",
        age=66,
        gender=Gender.FEMALE,
        living_situation=Living_situation.WITH_FAMILY,
        former_job="꽃집 사장",
        family_summary="딸이 한 명 있으며 현재 남편과 거주한다.",
        interests=["수다", "요가", "손자"],
        speech_style="외향적이지만 차분하게 이야기를 이어가는 것을 좋아한다.",
        technology_familiarity=0.45,
    ),

    traits=Traits(
        talkativeness=0.70,
        self_disclosure_tendency=0.4,
        question_receptivity=0.6,
        advice_receptivity=0.6,
        humor_receptivity=0.75,
        initial_trust_tendency=0.60,
        emotional_expressiveness=0.70,
        topic_persistence=0.80,
        conversation_initiative=0.70,
        social_warmth=0.80,
    ),

    preferences=Preferences(
        liked_topics=["꽃", "여행", "요가"],
        disliked_topics=["정치 논쟁"],
        sensitive_topics=[],
        preferred_agent_response_length=Preferred_agent_response_length.LONG,
        preferred_conversation_tone=Preferred_conversation_tone.WARM_AND_CALM,
        preferred_question_frequency=Preferred_question_frequency.MEDIUM, 
    ),

    initial_state=UserState(
        valence=0.60,
        arousal=0.35,
        trust=0.6,
        comfort=0.50,
        engagement=0.6,
        fatigue=0.10,
        loneliness=0.3,
        irritation=0.10,
        disclosure_readiness=0.20,
        desire_to_continue=0.55,
    ),

    hidden_goal=Hidden_goal(
        topic="고민 해소",
        need="항상 밝아보여 고민을 말 못하고 있기에 이를 들어주고 같이 공감해주기를 원한다.",
        disclosure_threshold=0.60,
    ),
)

# 고집 강한 예전 세대 사람.
AI_SKEPTICAL_SAMPLE = ElderlyPersona(
    persona_id="persona_sample_006",
    archetype=PersonaArchetype.AI_SKEPTICAL,

    identity=Identity(
        name="김주봉",
        age=76,
        gender=Gender.MALE,
        living_situation=Living_situation.ALONE,
        former_job="택시 운전사",
        family_summary="아내와 이혼 후 적적하게 살아간다.",
        interests=["음식", "술", "당구"],
        speech_style="고집이 강하며 잘 흥분한다.",
        technology_familiarity=0.2,
    ),

    traits=Traits(
        talkativeness=0.40,
        self_disclosure_tendency=0.3,
        question_receptivity=0.5,
        advice_receptivity=0.3,
        humor_receptivity=0.45,
        initial_trust_tendency=0.10,
        emotional_expressiveness=0.50,
        topic_persistence=0.50,
        conversation_initiative=0.30,
        social_warmth=0.40,
    ),

    preferences=Preferences(
        liked_topics=["음식", "당구", "정치 논쟁"],
        disliked_topics=["기술", "훈수"],
        sensitive_topics=["아내", "돈"],
        preferred_agent_response_length=Preferred_agent_response_length.SHORT,
        preferred_conversation_tone=Preferred_conversation_tone.DIRECT,
        preferred_question_frequency=Preferred_question_frequency.MEDIUM,
    ),

    initial_state=UserState(
        valence=-0.10,
        arousal=0.25,       
        trust=0.1,
        comfort=0.20,
        engagement=0.3,
        fatigue=0.10,
        loneliness=0.6,
        irritation=0.10,
        disclosure_readiness=0.20,
        desire_to_continue=0.55,
    ),

    hidden_goal=Hidden_goal(
        topic="대화",
        need="자신의 이야기를 들어주며 관계를 만들어나가기를 원한다.",
        disclosure_threshold=0.50,
    ),
)

SAMPLE_PERSONAS = [
    RESERVED_STORYTELLER_SAMPLE,
    SOCIAL_CONVERSATIONALIST_SAMPLE,
    ADVICE_SEEKER_SAMPLE,
    QUESTION_AVERSE_SAMPLE,
    HUMOR_FRIENDLY_SAMPLE,
    AI_SKEPTICAL_SAMPLE
]
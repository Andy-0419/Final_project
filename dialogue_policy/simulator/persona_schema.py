from dialogue_policy.simulator.persona_archetypes import PersonaArchetype
from enum import Enum
from pydantic import BaseModel, Field

class PersonaArchetype(str, Enum):
    RESERVED_STORYTELLER = "reserved_storyteller"
    SOCIAL_CONVERSATIONALIST = "social_conversationalist"
    ADVICE_SEEKER = "advice_seeker"
    QUESTION_AVERSE = "question_averse"
    HUMOR_FRIENDLY = "humor_friendly"
    AI_SKEPTICAL = "ai_skeptical"

class UserState(BaseModel):
    valence: float = Field(ge=-1.0, le=1.0)                 # 선택
    arousal: float = Field(ge=0.0, le=1.0)                  # 감정 활성도
    trust: float = Field(ge=0.0, le=1.0)
    comfort: float = Field(ge=0.0, le=1.0)
    engagement: float = Field(ge=0.0, le=1.0)
    fatigue: float = Field(ge=0.0, le=1.0)                  # 피로도
    loneliness: float = Field(ge=0.0, le=1.0)               # 선택
    irritation: float = Field(ge=0.0, le=1.0)               # 짜증, 불편함이 누적된 정도
    disclosure_readiness: float = Field(ge=0.0, le=1.0)     # 본인 이야기 할 준비가 되었는지
    desire_to_continue: float = Field(ge=0.0, le=1.0)

class Gender(str, Enum):
    MALE = "male"
    FEMALE = "female"
    OTHER = "other"

class Living_situation(str, Enum):
    ALONE = "alone"
    WITH_SPOUSE = "with_spouse"
    WITH_FAMILY = "with_family"
    CARE_FACILITY = "care_facility"

class Preferred_agent_response_length(str, Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"

class Preferred_conversation_tone(str, Enum):
    WARM_AND_CALM = "warm_and_calm"
    CASUAL = "casual"
    DIRECT = "direct"
    CHEERFUL = "cheerful"

class Preferred_question_frequency(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Identity(BaseModel):
    name: str
    age: int = Field(ge=65, le=90)
    gender: Gender
    living_situation: Living_situation
    former_job: str
    family_summary: str
    interests: list[str] = Field(min_length=1)
    speech_style: str
    technology_familiarity: float = Field(ge=0.0, le=1.0)

class Traits(BaseModel):
    talkativeness: float = Field(ge=0.0, le=1.0)                # 말 수
    self_disclosure_tendency: float = Field(ge=0.0, le=1.0)     # 자기 공개 성향
    question_receptivity: float = Field(ge=0.0, le=1.0)         # 질문 수용도
    advice_receptivity: float = Field(ge=0.0, le=1.0)           # 조언 수용도
    humor_receptivity: float = Field(ge=0.0, le=1.0)            # 유머 수용도
    initial_trust_tendency: float = Field(ge=0.0, le=1.0)
    emotional_expressiveness: float = Field(ge=0.0, le=1.0)
    topic_persistence: float = Field(ge=0.0, le=1.0)            # 주제 지속성
    conversation_initiative: float = Field(ge=0.0, le=1.0)
    social_warmth: float = Field(ge=0.0, le=1.0)

class Preferences(BaseModel):
    liked_topics: list[str] = Field(min_length=1)
    disliked_topics: list[str] = Field(default_factory=list)
    sensitive_topics: list[str] = Field(default_factory=list)
    preferred_agent_response_length: Preferred_agent_response_length             
    preferred_conversation_tone: Preferred_conversation_tone         
    preferred_question_frequency: Preferred_question_frequency  

class Hidden_goal(BaseModel):
    topic: str
    need: str
    disclosure_threshold: float = Field(ge=0.0, le=1.0)



class ElderlyPersona(BaseModel):

    persona_id : str
    archetype: PersonaArchetype                 
    initial_state : UserState
    identity : Identity
    traits : Traits
    preferences : Preferences
    hidden_goal : Hidden_goal


"""
identity = {
        "name": "김철수",
        "age": 78,
        "gender": "male",                       # enum
        "living_situation": "alone",            # enum
        "former_job": "teacher",
        "family_summary": "...",
        "interests": [...],
        "speech_style": "short, indirect, warm but initially reserved",
        "technology_familiarity": 0.25
    }

    traits = {
        "talkativeness": 0.35,
        "self_disclosure_tendency": 0.30,
        "question_receptivity": 0.45,
        "advice_receptivity": 0.20,
        "humor_receptivity": 0.65,
        "initial_trust_tendency": 0.25,
        "emotional_expressiveness": 0.40,
        "topic_persistence": 0.75,
        "conversation_initiative": 0.30,
        "social_warmth": 0.5
    }

    preferences = {
        "liked_topics": [...],
        "disliked_topics": [...],
        "sensitive_topics": [...],
        "preferred_agent_response_length": "short",             #enum
        "preferred_conversation_tone": "warm and calm",         #enum
        "preferred_question_frequency": "low",                  #enum
    }

    hidden_goal = {
        "topic": "memories of spouse",
        "need": "someone to listen without giving quick advice",
        "disclosure_threshold": 0.60
    }
"""
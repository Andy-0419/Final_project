from typing import Literal, TypeAlias, TypedDict


ReactionSource: TypeAlias = Literal[
    "deterministic",
    "rule_based",
    "human_annotation",
    "model_inferred",
    "llm_annotated",
]

ReactionValue: TypeAlias = float | int | None


class ReactionFeature(TypedDict):
    name: str
    value: ReactionValue
    mask: bool
    source: ReactionSource
    confidence: float | None


class ReactionSample(TypedDict):
    dataset: str
    conv_id: str
    turn_id: str
    targets: list[ReactionFeature]

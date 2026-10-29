"""Canonical parser output and integrated reaction-dataset row schemas.

ReactionFeature remains defined in dataset.reaction.schema; this module owns
interaction context and the combined persisted JSONL record.
"""
from __future__ import annotations
from typing import Any, Literal, NotRequired, TypedDict
from dataset.reaction.schema import ReactionFeature

class ContextTurn(TypedDict):
    role: Literal['user', 'agent']
    text: str

class InteractionRecord(TypedDict):
    dataset: str
    source_dataset: str
    conv_id: str
    turn_id: str
    split: str | None
    context: list[ContextTurn]  # preceding turns, ends with current_user
    current_user: str
    agent_response: str
    next_user: str | None
    strategy: str | None
    feedback: Any
    metadata: dict[str, Any]
    human_valence: NotRequired[int | None]

class IntegratedReactionRecord(InteractionRecord):
    targets: list[ReactionFeature]

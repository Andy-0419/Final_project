"""ESConv raw JSON -> common reaction interaction records.

Uses the existing termination-aware extractor, which keeps genuine final
seeker-supporter pairs. It does not run ReactionAnalyzer or write files.
"""
from __future__ import annotations
from pathlib import Path
from typing import Iterator
from dataset.reaction.integration_schema import InteractionRecord
from dialogue_policy.data.interaction_terminate import load_esconv_termination_interactions


def parse_esconv(raw_json: str | Path, max_context_turns: int | None = 6) -> Iterator[InteractionRecord]:
    for item in load_esconv_termination_interactions(raw_json, max_context_turns):
        yield {
            'dataset': 'esconv', 'source_dataset': 'esconv',
            'conv_id': str(item.conv_id), 'turn_id': str(item.turn_id),
            'split': item.split,
            'current_user': item.user_utterance,
            'agent_response': item.agent_response,
            'next_user': item.next_user_utterance,
            'context': item.context,
            'strategy': item.strategy,
            'feedback': item.feedback,
            'metadata': dict(item.metadata),
        }

"""Convert ESConv termination-aware interactions into standalone reaction JSONL."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from dataset.reaction.reaction_analyzer import ReactionAnalyzer
from dialogue_policy.data.interaction_terminate import load_esconv_termination_interactions


def build_esconv_reactions(raw_json: str | Path, output_jsonl: str | Path,
                           max_context_turns: int | None = 6) -> dict[str, int]:
    analyzer = ReactionAnalyzer()
    interactions = load_esconv_termination_interactions(raw_json, max_context_turns)
    output = Path(output_jsonl)
    output.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    with output.open('w', encoding='utf-8') as f:
        for item in interactions:
            row = analyzer.build_sample(
                dataset=item.dataset, conv_id=item.conv_id, turn_id=item.turn_id,
                current_user=item.user_utterance,
                next_user=item.next_user_utterance,
            )
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            counts['total'] += 1
            counts['observed_terminal'] += int(item.next_user_utterance is None)
    return dict(counts)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True, help='ESConv raw JSON path')
    p.add_argument('--output', default='dataset/data/reactions/esconv.jsonl')
    args = p.parse_args()
    print(build_esconv_reactions(args.input, args.output))

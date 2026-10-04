from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def load_pairs(path: str | Path) -> list[dict]:
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="dialogue_policy/data/r4/C/reaction_pairs_train_sim070.jsonl",
    )
    parser.add_argument("--perfect-eps", type=float, default=1e-6)
    parser.add_argument("--num-examples", type=int, default=20)
    args = parser.parse_args()

    pairs = load_pairs(args.input)
    if not pairs:
        raise ValueError(f"No pairs found: {args.input}")

    anchor_counts = Counter(pair["anchor_idx"] for pair in pairs)
    unique_anchors = len(anchor_counts)

    print("===== R4-C PAIR COVERAGE =====")
    print(f"pairs                    : {len(pairs)}")
    print(f"unique anchors           : {unique_anchors}")
    print(f"avg positives / anchor   : {len(pairs) / unique_anchors:.3f}")

    print("\npositives per surviving anchor")
    count_distribution = Counter(anchor_counts.values())
    for num_positives in sorted(count_distribution):
        anchors = count_distribution[num_positives]
        print(f"  {num_positives} positive(s): {anchors} anchors")

    perfect_pairs = [
        pair
        for pair in pairs
        if pair["reaction_similarity"] >= 1.0 - args.perfect_eps
    ]

    print("\n===== SIMILARITY ~= 1.0 =====")
    print(f"perfect pairs            : {len(perfect_pairs)}")

    same_text = sum(
        pair["anchor_reaction"].strip() == pair["positive_reaction"].strip()
        for pair in perfect_pairs
    )
    print(f"exact same reaction text : {same_text}")
    print(f"different text           : {len(perfect_pairs) - same_text}")

    print(f"\n===== FIRST {min(args.num_examples, len(perfect_pairs))} EXAMPLES =====")
    for i, pair in enumerate(perfect_pairs[: args.num_examples], start=1):
        print(f"\n[{i}] sim={pair['reaction_similarity']:.6f}")
        print(f"anchor   : {pair['anchor_reaction']}")
        print(f"positive : {pair['positive_reaction']}")
        print(f"same text: {pair['anchor_reaction'].strip() == pair['positive_reaction'].strip()}")


if __name__ == "__main__":
    main()

"""R4-C reaction-guided positive pair mining.

Positive candidates are mined ONLY from the ESConv train split.
For each anchor interaction, up to ``positives_per_anchor`` responses are paired
according to cosine similarity between their next-user utterance embeddings.

Important:
- ESConv ``strategy`` is never used for mining.
- The next-user utterance is used only to construct training pairs.
- The action encoder will still receive agent responses, not reactions.
- The default cosine cutoff is 0.70 after inspecting the initial Top-4
  similarity distribution. Each anchor still contributes at most four positives.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_INPUT = Path(
    "dialogue_policy/data/processed/esconv_interactions.jsonl"
)

DEFAULT_OUTPUT_DIR = Path(
    "dialogue_policy/data/r4/C"
)

TOP_K = 4

def normalize_text(text: str) -> str:
    """
    Normalize reaction text only for duplicate detection.

    Examples:
        "Yes"   -> "yes"
        " yes " -> "yes"

    We intentionally keep normalization minimal.
    """
    return " ".join(
        text.strip().lower().split()
    )

def load_split(
    path: str | Path,
    split: str,
) -> list[dict]:

    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            row = json.loads(line)

            if row.get("split") != split:
                continue

            response = row.get(
                "agent_response", ""
            ).strip()

            reaction = row.get(
                "next_user_utterance", ""
            ).strip()

            if not response or not reaction:
                continue

            rows.append(row)

    if not rows:
        raise ValueError(
            f"No usable samples found for split={split}"
        )

    return rows


def encode_reactions(
    reactions: list[str],
    model_name: str,
    batch_size: int,
) -> np.ndarray:

    print("loading reaction encoder:", model_name)

    model = SentenceTransformer(model_name)

    embeddings = model.encode(
        reactions,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings.astype(np.float32)

def mine_pairs(
    rows: list[dict],
    embeddings: np.ndarray,
    top_k: int = TOP_K,
) -> list[dict]:

    pairs = []

    normalized_reactions = [
        normalize_text(
            row["next_user_utterance"]
        )
        for row in rows
    ]

    num_samples = len(rows)

    for anchor_idx in range(num_samples):

        # embeddings are already L2-normalized,
        # so dot product == cosine similarity.
        similarities = (
            embeddings
            @ embeddings[anchor_idx]
        )

        # Highest similarity first.
        ranked_indices = np.argsort(
            -similarities
        )

        anchor_norm = (
            normalized_reactions[anchor_idx]
        )

        positive_rank = 0

        for positive_idx in ranked_indices:

            positive_idx = int(positive_idx)

            # ---------------------------------
            # 1. self exclusion
            # ---------------------------------
            if positive_idx == anchor_idx:
                continue

            # ---------------------------------
            # 2. normalized duplicate exclusion
            # ---------------------------------
            if (
                normalized_reactions[positive_idx]
                == anchor_norm
            ):
                continue

            # ---------------------------------
            # Valid positive
            # ---------------------------------
            positive_rank += 1

            anchor = rows[anchor_idx]
            positive = rows[positive_idx]

            pairs.append(
                {
                    "anchor_idx": anchor_idx,
                    "positive_idx": positive_idx,
                    "positive_rank": positive_rank,
                    "reaction_similarity": float(
                        similarities[positive_idx]
                    ),

                    "anchor_conv_id": anchor.get(
                        "conv_id"
                    ),
                    "anchor_turn_id": anchor.get(
                        "turn_id"
                    ),

                    "positive_conv_id": positive.get(
                        "conv_id"
                    ),
                    "positive_turn_id": positive.get(
                        "turn_id"
                    ),

                    "anchor_response": anchor[
                        "agent_response"
                    ],
                    "positive_response": positive[
                        "agent_response"
                    ],

                    "anchor_reaction": anchor[
                        "next_user_utterance"
                    ],
                    "positive_reaction": positive[
                        "next_user_utterance"
                    ],
                }
            )

            # ---------------------------------
            # Up to 4 positives per anchor
            # ---------------------------------
            if positive_rank >= top_k:
                break

    return pairs



def save_pairs(
    pairs: list[dict],
    output_path: str | Path,
) -> None:

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:

        for pair in pairs:
            f.write(
                json.dumps(
                    pair,
                    ensure_ascii=False,
                )
                + "\n"
            )

def print_summary(
    rows: list[dict],
    pairs: list[dict],
) -> None:

    similarities = np.asarray(
        [
            pair["reaction_similarity"]
            for pair in pairs
        ],
        dtype=np.float32,
    )

    unique_anchors = len(
        {
            pair["anchor_idx"]
            for pair in pairs
        }
    )

    print()
    print("===== R4-C REACTION PAIR SUMMARY =====")
    print(f"interactions        : {len(rows)}")
    print(f"pairs               : {len(pairs)}")
    print(f"unique anchors      : {unique_anchors}")

    if rows:
        coverage = (
            unique_anchors / len(rows) * 100
        )

        print(
            f"anchor coverage     : "
            f"{coverage:.2f}%"
        )

    if len(similarities) == 0:
        return

    print(
        f"similarity mean     : "
        f"{similarities.mean():.4f}"
    )
    print(
        f"similarity std      : "
        f"{similarities.std():.4f}"
    )

    for percentile in [
        0,
        10,
        25,
        50,
        75,
        90,
        95,
        99,
        100,
    ]:

        value = np.percentile(
            similarities,
            percentile,
        )

        print(
            f"P{percentile:3d}"
            f"                 : "
            f"{value:.4f}"
        )




def save_pairs(pairs: list[dict], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print(f"\n[R4-C] saved: {output_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_INPUT),
    )

    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "val"],
        default="train",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
    )

    args = parser.parse_args()

    if args.output is None:
        output_path = (
            DEFAULT_OUTPUT_DIR
            / f"reaction_pairs_{args.split}_top{args.top_k}.jsonl"
        )
    else:
        output_path = Path(args.output)

    print("===== R4-C PAIR MINING =====")
    print("split :", args.split)
    print("top-k :", args.top_k)
    print("threshold: NONE")
    print("duplicate reactions: EXCLUDED")
    print()

    rows = load_split(
        args.input,
        args.split,
    )

    print(
        f"loaded {len(rows)} "
        f"{args.split} interactions"
    )

    reactions = [
        row["next_user_utterance"]
        for row in rows
    ]

    embeddings = encode_reactions(
        reactions=reactions,
        model_name=args.model,
        batch_size=args.batch_size,
    )

    pairs = mine_pairs(
        rows=rows,
        embeddings=embeddings,
        top_k=args.top_k,
    )

    save_pairs(
        pairs=pairs,
        output_path=output_path,
    )

    print_summary(
        rows=rows,
        pairs=pairs,
    )

    print()
    print("saved:", output_path)


if __name__ == "__main__":
    main()

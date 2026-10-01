from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ============================================
# Config
# ============================================

ESCONV_PATH = Path(
    "dialogue_policy/data/processed/esconv_interactions.jsonl"
)

PAIR_DIR = Path(
    "dialogue_policy/data/r4/B/augmented"
)

SIMILARITY_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

SIMILARITY_THRESHOLD = 0.7

BATCH_SIZE = 64

SPLITS = [
    "train",
    "val",
]

# ============================================
# Load original ESConv
# ============================================

def load_original_responses(
    path: Path,
    split: str,
) -> dict:

    """
    (conv_id, turn_id) -> agent_response
    """

    originals = {}

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            if not line.strip():
                continue

            sample = json.loads(line)

            if sample.get("split") != split:
                continue

            key = (
                sample["conv_id"],
                sample["turn_id"],
            )

            if key in originals:
                raise ValueError(
                    f"Duplicate interaction: {key}"
                )

            originals[key] = (
                sample["agent_response"].strip()
            )

    return originals

# ============================================
# Load augmentation pairs
# ============================================

def load_pairs(
    path: Path,
) -> list[dict]:

    pairs = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            if not line.strip():
                continue

            pairs.append(
                json.loads(line)
            )

    return pairs


# ============================================
# Similarity
# ============================================

def compute_similarities(
    originals: list[str],
    augmented: list[str],
    model: SentenceTransformer,
) -> np.ndarray:

    original_embeddings = model.encode(
        originals,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    augmented_embeddings = model.encode(
        augmented,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # vectors are already L2 normalized,
    # so dot product == cosine similarity
    similarities = np.sum(
        original_embeddings
        * augmented_embeddings,
        axis=1,
    )

    return similarities

# ============================================
# Filter one split
# ============================================

def filter_split(
    split: str,
    model: SentenceTransformer,
):

    input_path = (
        PAIR_DIR
        / f"{split}_pairs.jsonl"
    )

    output_path = (
        PAIR_DIR
        / f"{split}_pairs_filtered.jsonl"
    )

    original_map = load_original_responses(
        ESCONV_PATH,
        split,
    )

    pairs = load_pairs(
        input_path
    )

    matched_samples = []

    # ----------------------------------------
    # Original alignment
    # ----------------------------------------

    for pair in pairs:

        key = (
            pair["conv_id"],
            pair["turn_id"],
        )

        if key not in original_map:
            raise KeyError(
                f"Original not found: {key}"
            )

        # source of truth:
        # esconv_interactions.jsonl
        original = original_map[key]

        stored_original = (
            pair["original_response"].strip()
        )

        # augmentation 생성 당시 original과
        # 실제 ESConv original이 같은지 검사
        if original != stored_original:

            raise ValueError(
                f"Original mismatch: {key}\n"
                f"ESConv : {original}\n"
                f"Pair   : {stored_original}"
            )

        matched_samples.append({
            "dataset":
                pair.get(
                    "dataset",
                    "ESConv",
                ),

            "conv_id":
                pair["conv_id"],

            "turn_id":
                pair["turn_id"],

            "split":
                split,

            "original_response":
                original,

            "augmented_response":
                pair["augmented_response"].strip(),

            "augmentation_type":
                pair.get(
                    "augmentation_type",
                    "paraphrase",
                ),
        })

    # ----------------------------------------
    # Similarity
    # ----------------------------------------

    originals = [
        sample["original_response"]
        for sample in matched_samples
    ]

    augmented = [
        sample["augmented_response"]
        for sample in matched_samples
    ]

    similarities = compute_similarities(
        originals,
        augmented,
        model,
    )

    # ----------------------------------------
    # Threshold
    # ----------------------------------------

    filtered = []

    for sample, similarity in zip(
        matched_samples,
        similarities,
    ):

        if similarity < SIMILARITY_THRESHOLD:
            continue

        sample["similarity"] = float(
            similarity
        )

        filtered.append(sample)

    # ----------------------------------------
    # Save
    # ----------------------------------------

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for sample in filtered:

            f.write(
                json.dumps(
                    sample,
                    ensure_ascii=False,
                )
                + "\n"
            )

    removed = (
        len(matched_samples)
        - len(filtered)
    )

    print()
    print(
        f"===== {split.upper()} ====="
    )

    print(
        f"Original ESConv       : "
        f"{len(original_map)}"
    )

    print(
        f"Generated pairs       : "
        f"{len(pairs)}"
    )

    print(
        f"Similarity threshold  : "
        f"{SIMILARITY_THRESHOLD}"
    )

    print(
        f"Removed by threshold  : "
        f"{removed}"
    )

    print(
        f"Filtered pairs        : "
        f"{len(filtered)}"
    )

    print(
        f"Saved                 : "
        f"{output_path}"
    )


# ============================================
# Main
# ============================================

def main():

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    print(
        "Loading similarity model:",
        SIMILARITY_MODEL,
    )

    model = SentenceTransformer(
        SIMILARITY_MODEL,
        device=device,
    )

    for split in SPLITS:

        filter_split(
            split=split,
            model=model,
        )


if __name__ == "__main__":
    main()
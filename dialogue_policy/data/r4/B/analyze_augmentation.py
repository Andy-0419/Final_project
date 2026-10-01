import json
import random
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import paired_cosine_distances


DATA_DIR = Path(
    "dialogue_policy/data/r4/B/augmented"
)

SPLITS = ["train", "val"]

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

BATCH_SIZE = 64
SEED = 42

NUM_RANDOM_SAMPLES = 20
NUM_LOWEST_SAMPLES = 20



def load_pairs(path: Path):

    pairs = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            if not line.strip():
                continue

            pairs.append(json.loads(line))

    return pairs


def compute_similarity(
    pairs,
    model,
):

    originals = [
        pair["original_response"]
        for pair in pairs
    ]

    augmented = [
        pair["augmented_response"]
        for pair in pairs
    ]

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

    similarities = (
        1
        - paired_cosine_distances(
            original_embeddings,
            augmented_embeddings,
        )
    )

    return similarities


def get_word_count(text):
    return len(text.split())

def analyze_lengths(pairs):

    original_lengths = np.array([
        get_word_count(pair["original_response"])
        for pair in pairs
    ])

    augmented_lengths = np.array([
        get_word_count(pair["augmented_response"])
        for pair in pairs
    ])

    ratios = (
        augmented_lengths
        / np.maximum(original_lengths, 1)
    )

    print()
    print("===== LENGTH =====")

    print(
        f"Original mean : "
        f"{original_lengths.mean():.2f}"
    )

    print(
        f"Augmented mean: "
        f"{augmented_lengths.mean():.2f}"
    )

    print(
        f"Length ratio  : "
        f"{ratios.mean():.3f}"
    )

    print(
        f"Ratio std     : "
        f"{ratios.std():.3f}"
    )


def analyze_similarity(similarities):

    print()
    print("===== SEMANTIC SIMILARITY =====")

    print(
        f"Mean   : {similarities.mean():.4f}"
    )

    print(
        f"Std    : {similarities.std():.4f}"
    )

    print(
        f"Min    : {similarities.min():.4f}"
    )

    print(
        f"25%    : {np.percentile(similarities, 25):.4f}"
    )

    print(
        f"Median : {np.median(similarities):.4f}"
    )

    print(
        f"75%    : {np.percentile(similarities, 75):.4f}"
    )

    print(
        f"Max    : {similarities.max():.4f}"
    )

    for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:

        count = np.sum(
            similarities < threshold
        )

        ratio = (
            count
            / len(similarities)
        )

        print(
            f"Similarity < {threshold:.1f}: "
            f"{count:5d} "
            f"({ratio:.2%})"
        )


def print_pair(
    pair,
    similarity,
    index,
):

    print()
    print("-" * 80)

    print(
        f"index      : {index}"
    )

    print(
        f"conv_id    : {pair['conv_id']}"
    )

    print(
        f"turn_id    : {pair['turn_id']}"
    )

    print(
        f"similarity : {similarity:.4f}"
    )

    print()
    print(
        "ORIGINAL :",
        pair["original_response"],
    )

    print(
        "AUGMENTED:",
        pair["augmented_response"],
    )


def inspect_samples(
    pairs,
    similarities,
):

    rng = random.Random(SEED)

    # ----------------------------
    # Random samples
    # ----------------------------

    print()
    print()
    print(
        "===== RANDOM SAMPLES ====="
    )

    indices = rng.sample(
        range(len(pairs)),
        min(
            NUM_RANDOM_SAMPLES,
            len(pairs),
        ),
    )

    for idx in indices:

        print_pair(
            pairs[idx],
            similarities[idx],
            idx,
        )

    # ----------------------------
    # Lowest similarity
    # ----------------------------

    print()
    print()
    print(
        "===== LOWEST SIMILARITY ====="
    )

    lowest_indices = np.argsort(
        similarities
    )[:NUM_LOWEST_SAMPLES]

    for idx in lowest_indices:

        print_pair(
            pairs[idx],
            similarities[idx],
            idx,
        )


def analyze_split(
    split,
    model,
):

    path = (
        DATA_DIR
        / f"{split}_pairs.jsonl"
    )

    pairs = load_pairs(path)

    print()
    print("=" * 80)
    print(
        f"R4-B AUGMENTATION ANALYSIS: "
        f"{split.upper()}"
    )
    print("=" * 80)

    print(
        "Pairs:",
        len(pairs),
    )

    similarities = compute_similarity(
        pairs,
        model,
    )

    analyze_similarity(
        similarities
    )

    analyze_lengths(
        pairs
    )

    inspect_samples(
        pairs,
        similarities,
    )


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "device:",
        device,
    )

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    for split in SPLITS:

        analyze_split(
            split,
            model,
        )


if __name__ == "__main__":
    main()
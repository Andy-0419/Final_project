import json
import numpy as np
import sys
from collections import Counter

from sklearn.cluster import KMeans

JSONL_PATH = "dialogue_policy/data/processed/esconv_interactions.jsonl"

R0_EMBEDDING_PATH = "dialogue_policy/data/embeddings/r0_response_train.npy"
R1_EMBEDDING_PATH = "dialogue_policy/data/embeddings/r1_context_train.npy"
R2_EMBEDDING_PATH = "dialogue_policy/data/embeddings/r2_separate_train.npy"
R3_H_EMBEDDING_PATH = "dialogue_policy/data/embeddings/r3_h_train.npy"
R3_Z_EMBEDDING_PATH = "dialogue_policy/data/embeddings/r3_z_train.npy"
R3_D_Z_EMBEDDING_PATH = "dialogue_policy/data/embeddings/r3_d_z_train.npy"
R3_D_H_EMBEDDING_PATH = "dialogue_policy/data/embeddings/r3_d_h_train.npy"

def load_samples(
    jsonl_path: str,
    split: str = "train"
):
    samples = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)

            if sample["split"] != split:
                continue

            samples.append(sample)

    return samples

def format_context(
    context: list[dict]
) -> str:

    lines = []

    for turn in context:

        role = turn["role"]

        if role == "user":
            speaker = "USER"
        elif role == "agent":
            speaker = "AGENT"
        else:
            speaker = role.upper()

        lines.append(
            f"{speaker}: {turn['text']}"
        )

    return "\n".join(lines)

def inspect_clusters(
    X: np.ndarray,
    samples: list[dict],
    k: int,
    representation_name: str,
    top_n: int = 5
):
    assert len(X) == len(samples), (
        f"embedding/sample mismatch: "
        f"{len(X)} != {len(samples)}"
    )

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init="auto"
    )

    cluster_ids = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_

    print(
        f"\n\n"
        f"========================================\n"
        f"{representation_name} | K={k}\n"
        f"========================================"
    )

    for cluster_id in range(k):

        indices = np.where(
            cluster_ids == cluster_id
        )[0]

        cluster_embeddings = X[indices]

        distances = np.linalg.norm(
            cluster_embeddings - centers[cluster_id], axis=1
        )

        nearest_order = np.argsort(distances)

        nearest_indices = indices[
            nearest_order[:top_n]
        ]

        print(
            f"\n\n"
            f"========== CLUSTER {cluster_id} =========="
        )

        print(
            f"cluster size: {len(indices)}"
        )

        for rank, sample_idx in enumerate(
            nearest_indices,
            start=1
        ):
            sample = samples[sample_idx]

            distance = np.linalg.norm(
                X[sample_idx] - centers[cluster_id]
            )

            print(
                f"\n"
                f"--- #{rank} "
                f"(distance={distance:.4f}) ---"
            )

            print(
                f"STRATEGY: "
                f"{sample['strategy']}"
            )

            if representation_name in ["R1", "R2"]:

                print("\n[CONTEXT]")
                print(
                    format_context(
                        sample["context"]
                    )
                )

            print("\n[RESPONSE]")
            print(
                sample["agent_response"]
            )

    print_strategy_distribution(
        cluster_ids=cluster_ids,
        samples=samples,
        k=k
    )

def print_strategy_distribution(
    cluster_ids: np.ndarray,
    samples: list[dict],
    k: int
):
    assert len(cluster_ids) == len(samples), (
        f"cluster/sample mismatch: "
        f"{len(cluster_ids)} != {len(samples)}"
    )

    print(
        "\n\n"
        "========================================\n"
        "CLUSTER STRATEGY DISTRIBUTION\n"
        "========================================"
    )

    for cluster_id in range(k):
        indices = np.where(cluster_ids == cluster_id)[0]

        strategies = [
            samples[i]["strategy"]
            for i in indices
        ]

        counts = Counter(strategies)
        total = len(strategies)

        print(
            f"\n"
            f"========== CLUSTER {cluster_id} =========="
        )
        print(f"cluster size: {total}")

        top_strategy, top_count = counts.most_common(1)[0]
        top_ratio = top_count / total

        print(
            f"dominant strategy: "
            f"{top_strategy} ({top_ratio:.2%})"
        )

        for strategy, count in counts.most_common():
            ratio = count / total

            print(
                f"{strategy:<30} "
                f"{count:>5} "
                f"({ratio:>6.2%})"
            )


def main():
    
    print("saving...")
    log_file = open(
        "cluster_inspection.txt",
        "w",
        encoding="utf-8"
    )

    sys.stdout = log_file

    samples = load_samples(
        JSONL_PATH,
        split="train"
    )

    X_r0 = np.load(
        R0_EMBEDDING_PATH
    )

    X_r3_d_z = np.load(
        R3_D_Z_EMBEDDING_PATH
    )

    X_r3_d_h = np.load(
        R3_D_H_EMBEDDING_PATH
    )

    print(
        "samples:",
        len(samples)
    )

    print(
        "R0:",
        X_r0.shape
    )

    print(
        "R1:",
        X_r3_d_z.shape
    )

    print(
        "R2:",
        X_r3_d_h.shape
    )

    # R0 대표 후보
    

    # R3_z 대표 후보
    inspect_clusters(
        X=X_r3_d_z,
        samples=samples,
        k=8,
        representation_name="R3_d_z",
        top_n=5
    )

    # R3_h 대표 후보
    inspect_clusters(
        X=X_r3_d_h,
        samples=samples,
        k=8,
        representation_name="R3_d_h",
        top_n=5
    )
    log_file.close()


if __name__ == "__main__":
    main()
"""
cluster_experiment.py
    ├─ fit KMeans
    ├─ predict
    └─ K sweep
"""

from dialogue_policy.data.representation import DialogueRepresentation
import numpy as np
import json
from sklearn.cluster import KMeans
from dialogue_policy.data.cluster_metrics import evaluate_clustering
from sklearn.preprocessing import normalize
from dialogue_policy.data.r3.representation_metrics import (
    evaluate_representation,
    print_representation_metrics,
)

representataion = DialogueRepresentation()
JSONL_PATH = "dialogue_policy/data/processed/esconv_interactions.jsonl"

def load_strategy_labels(
    jsonl_path: str,
    split: str
):
    strategies = []

    with open(
        jsonl_path,
        "r",
        encoding="utf-8"
    ) as f:
        for line in f:
            sample = json.loads(line)

            if sample["split"] != split:
                continue

            strategies.append(sample["strategy"])

    return np.array(strategies)

#X_train = representataion.separate_context_response(
#    "dialogue_policy/data/processed/esconv_interactions.jsonl",
#    split="train"
#)

#print(X_train.shape)

#np.save("dialogue_policy/data/embeddings/r2_separate_train.npy", X_train)
#print("X_train saved")


def main():
    K_VALUES = [8, 12, 16, 20, 24, 30]

    X_train = np.load(
    "dialogue_policy/data/embeddings/r3_z_train.npy"
    )


    strategy_train = load_strategy_labels(
        JSONL_PATH,
        split="train"
    )

    rep_metrics = evaluate_representation(
        X_train,
        strategy_train,
        knn_k=5
    )

    print_representation_metrics(rep_metrics)
'''
    for k in K_VALUES:
        print (f"\n====== K = {k} ======")

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init="auto"
        )

        cluster_ids = kmeans.fit_predict(X_train)

        metrics = evaluate_clustering(
            X_train,
            cluster_ids,
            true_labels=strategy_train
        )

        print(
            f"Silhouette        : "
            f"{metrics['silhouette']:.4f}"
        )

        print(
        f"Davies-Bouldin        : "
        f"{metrics['davies_bouldin']:.4f}"
        )

        print(
            f"NMI               : "
            f"{metrics['nmi']:.4f}"
        )

        print(
            f"ARI               : "
            f"{metrics['ari']:.4f}"
        )

        print(
            f"Purity            : "
            f"{metrics['purity']:.4f}"
        )

        print(
            f"Cluster size      : "
            f"{metrics['min_cluster_size']} "
            f"~ "
            f"{metrics['max_cluster_size']}"
        )
'''

if __name__ == "__main__":
    main()
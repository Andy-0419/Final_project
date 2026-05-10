import pickle
from collections import defaultdict

from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.data.text_encoder import TextEncoder

print("loading kmeans...")
with open("kmeans.pkl", "rb") as f:
    kmeans = pickle.load(f)

encoder = TextEncoder()

pairs = load_dialogue_pairs()

pairs = pairs[:10000]

responses = [r for _, r in pairs]

print("embedding responses...")

embeddings = encoder.model.encode(
    responses,
    batch_size=64,
    show_progress_bar=True
)

print("predicting clusters...")

cluster_ids = kmeans.predict(embeddings)

cluster_responses = defaultdict(list)

for cid, response in zip(cluster_ids, responses):
    cluster_responses[cid].append(response)

print("\n===== CLUSTER ANALYSIS =====")

for cid in sorted(cluster_responses.keys()):

    print(f"\n--- CLUSTER {cid} ---")

    for s in cluster_responses[cid][:10]:
        print("-", s)
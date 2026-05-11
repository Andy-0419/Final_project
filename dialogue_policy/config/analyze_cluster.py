import pickle
import numpy as np
from collections import defaultdict

from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.data.text_encoder import TextEncoder
from dialogue_policy.models.emotion_model import EmotionModel

print("loading kmeans...")
with open("kmeans.pkl", "rb") as f:
    kmeans = pickle.load(f)

encoder = TextEncoder()
emotion_model = EmotionModel()

triples = load_dialogue_pairs()

triples = triples[:2000]

dialogue_texts = [
    f"USER: {u} [SEP] BOT: {r}"
    for u, r, _ in triples
]

user_inputs = [u for u, _, _ in triples]
next_users = [n for _, _, n in triples]

user_states = emotion_model.batch_predict(user_inputs)
next_states = emotion_model.batch_predict(next_users)
delta_states = next_states - user_states

dialogue_embeddings = encoder.model.encode(
    dialogue_texts,
    batch_size=64,
    show_progress_bar=True
).astype(np.float32)

cluster_features = np.concatenate([
    dialogue_embeddings,
    delta_states
], axis=1)

print("predicting clusters...")

cluster_ids = kmeans.predict(cluster_features)

cluster_responses = defaultdict(list)

for i, (cid, (user_input, response, next_user)) in enumerate(
    zip(cluster_ids, triples)
    ):

    dv, da, de = delta_states[i]

    cluster_responses[cid].append({
        "user": user_input,
        "response": response,
        "delta": (dv, da, de)
    })

print("\n===== CLUSTER ANALYSIS =====")

for cid in sorted(cluster_responses.keys()):

    print(f"\n--- CLUSTER {cid} ---")

    for s in cluster_responses[cid][:10]:

        dv, da, de = s["delta"]

        print(f"\nUSER: {s['user']}")
        print(f"BOT : {s['response']}")
        print(
            f"DELTA -> "
            f"v:{dv:+.2f} "
            f"a:{da:+.2f} "
            f"e:{de:+.2f}"
        )
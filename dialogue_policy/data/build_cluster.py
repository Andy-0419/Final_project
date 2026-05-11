import pickle
import numpy as np

from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.data.text_encoder import TextEncoder
from dialogue_policy.models.emotion_model import EmotionModel
from dialogue_policy.data.action_clustering import ActionCluster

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

print("emotion...")
user_states = emotion_model.batch_predict(user_inputs)
next_states = emotion_model.batch_predict(next_users)

delta_states = next_states - user_states

print("embedding...")
dialogue_embeddings = encoder.model.encode(
    dialogue_texts,
    batch_size=64,
    show_progress_bar=True
).astype(np.float32)

cluster_features = np.concatenate([
    dialogue_embeddings,
    delta_states
], axis=1)

print("clustering...")
cluster = ActionCluster(n_clusters=20)
cluster.fit(cluster_features)

with open("kmeans.pkl", "wb") as f:
    pickle.dump(cluster.kmeans, f)

print("saved new kmeans.pkl")
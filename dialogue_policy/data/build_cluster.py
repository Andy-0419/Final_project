import pickle
import numpy as np

from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs
from dialogue_policy.data.text_encoder import TextEncoder
from dialogue_policy.models.emotion_model import EmotionModel
from dialogue_policy.data.action_clustering import ActionCluster

encoder = TextEncoder()

with open("/content/triples.pkl", "rb") as f:
    triples = pickle.load(f)
print("loaded triples: ", len(triples))

dialogue_texts = [
    f"USER: {u} [SEP] BOT: {r}"
    for u, r, _, _ in triples
]

user_inputs = [u for u, _, _, _ in triples]
next_users = [n for _, _, n, _ in triples]
responses = [r for _, r, _, _ in triples]


print("user embedding...")
user_embeddings = encoder.model.encode(
    user_inputs,
    batch_size=64,
    show_progress_bar=True
).astype(np.float32)

print("next user embeddings...")
next_user_embeddings = encoder.model.encode(
    next_users,
    batch_size=64,
    show_progress_bar=True
).astype(np.float32)

print("response embeddings")
responses_embeddings = encoder.model.encode(
    responses,
    batch_size=64,
    show_progress_bar=True
).astype(np.float32)

transition_embeddings = (
    next_user_embeddings - user_embeddings
)

cluster_features = np.concatenate([
    responses_embeddings,
    user_embeddings,
    next_user_embeddings,
    transition_embeddings
], axis=1)

print("clustering...")
cluster = ActionCluster(n_clusters=30)
cluster.fit(cluster_features)
cluster_ids = cluster.predict(cluster_features)

np.save("cluster_features.npy", cluster_features)
np.save("cluster_ids.npy", cluster_ids)

with open("kmeans_persona.pkl", "wb") as f:
    pickle.dump(cluster.kmeans, f)

print("saved new kmeans_persona.pkl")
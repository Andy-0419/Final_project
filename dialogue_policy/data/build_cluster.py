import pickle

from dialogue_policy.data.action_clustering import ActionCluster
from dialogue_policy.data.dialogue_dataset import load_dialogue_pairs

print("loading pairs...")

pairs = load_dialogue_pairs()
pairs = pairs[:10000]

responses = [r for _, r in pairs]

print("building cluster...")

cluster = ActionCluster(n_clusters=20)

cluster.fit(responses)

print("saving kmeans...")

with open("kmeans.pkl", "wb") as f:
    pickle.dump(cluster.kmeans, f)

print("done")
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import numpy as np


class ActionCluster:
    def __init__(self, n_clusters=20):
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")
        self.kmeans = KMeans(n_clusters=n_clusters)

    def fit(self, responses):
        embeddings = self.encoder.encode(responses)
        self.kmeans.fit(embeddings)
        return embeddings
    
    def predict(self, response):
        emb = self.encoder.encode([response])
        cluster_id = self.kmeans.predict(emb)[0]
        return cluster_id
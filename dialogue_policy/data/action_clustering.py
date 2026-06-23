from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import numpy as np


class ActionCluster:
    def __init__(self, n_clusters=30):
        #self.encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)

    def fit(self, features):
        #embeddings = self.encoder.encode(responses, batch_size=64, show_progress_bar=True).astype(np.float64)
        self.kmeans.fit(features)
    
    def predict(self, features):
        #emb = self.encoder.encode([response]).astype(np.float64)
        return self.kmeans.predict(features)
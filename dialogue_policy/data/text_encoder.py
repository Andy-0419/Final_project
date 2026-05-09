from sentence_transformers import SentenceTransformer
import numpy as np

class TextEncoder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def encode(self, text):
        emb = self.model.encode(text)
        return np.array(emb)
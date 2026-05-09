from transformers import AutoTokenizer, AutoModelForSequenceClassification
from deep_translator import GoogleTranslator
import torch
import torch.nn.functional as F
import numpy as np

class EmotionModel:
    def __init__(self, model_name="j-hartmann/emotion-english-distilroberta-base"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

        self.label_map = {
            "joy": 0.8,
            "neutral": 0.0,
            "sadness": -0.6,
            "anger": -0.8,
            "fear": -0.5,
            "disgust": -0.7,
            "surprise": 0.2
        }

    def predict(self, text):

        try:
            text_en = GoogleTranslator(source="ko", target="en").translate(text)
        except:
            text_en = text
    
        inputs = self.tokenizer(text_en, return_tensors="pt", truncation=True)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)

        probs = probs[0].cpu().numpy()
        labels = self.model.config.id2label

        top_idx = probs.argmax()
        emotion = labels[top_idx]

        valence = self.label_map.get(emotion, 0.0)

        if emotion in ["anger", "fear"]:
            arousal = 0.8
        elif emotion == "joy":
            arousal = 0.6
        else:
            arousal = 0.4

        engagement = 0.6

        return valence, arousal, engagement, emotion
    

    # rule based 감정 보정기 -> 추후 학습을 통해 도출되도록 변경
def adjust_state(text, v, a, e):
    if "죽고싶" in text:
        v = min(v, -0.9)
        a = max(a, 0.9)
    
    if "짜증" in text:
        v -= 0.3
    
    if "ㅋㅋ" in text or "ㅎㅎ" in text:
        v += 0.2
        a += 0.1

    return np.clip(v, -1, 1), np.clip(a, 0, 1), np.clip(e, 0, 1)
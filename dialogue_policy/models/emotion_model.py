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
    
    def batch_predict(self, texts, batch_size=64):

        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            translated_batch = []

            for t in batch:
                try:
                    translated_batch.append(
                        GoogleTranslator(source="ko", target="en").translate(t)
                    )
                except:
                    translated_batch.append(t)

            inputs = self.tokenizer(
                translated_batch,
                return_tensors="pt",
                truncation=True,
                padding=True
            )

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = F.softmax(outputs.logits, dim=-1)
            
            probs = probs.cpu().numpy()

            for p in probs:

                top_idx = p.argmax()
                emotion = self.model.config.id2label[top_idx]

                valence = self.label_map.get(emotion, 0.0)

                if emotion in ["anger", "fear"]:
                    arousal = 0.8
                elif emotion == "joy":
                    arousal = 0.6
                else:
                    arousal = 0.4
                
                engagement = 0.6

                results.append([
                    valence,
                    arousal,
                    engagement
                ])
        
        return np.array(results, dtype=np.float32)
    


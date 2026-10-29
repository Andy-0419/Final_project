"""Inference adapters for trained Valence-v0 and Engagement-v0 MiniLM checkpoints.

Both adapters return (class_id, max_softmax_probability). Confidence is a raw
softmax score, NOT a calibrated probability. Class ids follow training labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence


class _MiniLMReactionPredictor:
    def __init__(self, checkpoint_path: str | Path, kind: str, device: str | None = None,
                 max_length: int | None = None):
        import torch
        from torch import nn
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.kind = kind
        path = Path(checkpoint_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{kind} checkpoint not found: {path}")
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
            raise ValueError(f"Unexpected {kind} checkpoint format: {path}")
        state = checkpoint['model_state_dict']
        if kind == 'valence':
            model_id = checkpoint.get('model_id', 'sentence-transformers/all-MiniLM-L6-v2')
            head_name = 'classifier'
            self.max_length = max_length or int(checkpoint.get('max_length', 128))
        elif kind == 'engagement':
            model_id = checkpoint.get('encoder_name', 'sentence-transformers/all-MiniLM-L6-v2')
            head_name = 'head'
            self.max_length = max_length or int(checkpoint.get('max_length', 256))
        else:
            raise ValueError(f"Unknown kind: {kind}")
        if self.max_length < 1:
            raise ValueError('max_length must be positive')
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        encoder = AutoModel.from_pretrained(model_id)

        class _Classifier(nn.Module):
            def __init__(self, enc, name):
                super().__init__()
                self.encoder = enc
                setattr(self, name, nn.Linear(enc.config.hidden_size, 3))
                self.head_name = name

            def forward(self, **tokens):
                hidden = self.encoder(**tokens).last_hidden_state
                mask = tokens['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                return getattr(self, self.head_name)(pooled)

        self.model = _Classifier(encoder, head_name)
        # Strict loading detects accidental checkpoint/model architecture mismatch.
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def predict_batch(self, texts: Sequence[str], batch_size: int = 32) -> list[tuple[int, float]]:
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('predict_batch requires nonempty strings')
        predictions: list[tuple[int, float]] = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i:i + batch_size])
                tokens = self.tokenizer(batch, padding=True, truncation=True,
                                        max_length=self.max_length, return_tensors='pt')
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                probabilities = self.model(**tokens).softmax(dim=-1)
                confidence, label = probabilities.max(dim=-1)
                predictions.extend((int(y), float(p)) for y, p in
                                   zip(label.cpu().tolist(), confidence.cpu().tolist()))
        return predictions

    def predict(self, text: str) -> tuple[int, float]:
        return self.predict_batch([text])[0]


class ValencePredictor(_MiniLMReactionPredictor):
    """0=negative, 1=neutral, 2=positive (EmoWOZ labels)."""
    def __init__(self, checkpoint_path: str | Path, device: str | None = None,
                 max_length: int | None = None):
        super().__init__(checkpoint_path, 'valence', device, max_length)


class EngagementPredictor(_MiniLMReactionPredictor):
    """0=disengaged, 1=managing, 2=engaged (CONVERSE labels)."""
    def __init__(self, checkpoint_path: str | Path, device: str | None = None,
                 max_length: int | None = None):
        super().__init__(checkpoint_path, 'engagement', device, max_length)

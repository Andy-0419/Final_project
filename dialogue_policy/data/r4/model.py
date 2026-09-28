from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel, AutoTokenizer

class ProjectionHead(nn.Module):

    def __init__(
        self,
        input_dim: int,
        projection_dim: int = 128,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = input_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim)
        )

    def forward(self, x):
        return self.net(x)

class R4Encoder(nn.Module):

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        projection_dim=128,
        projection_hidden_dim: int | None = None,
        projection_dropout: float = 0.0,
    ):
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_dim = self.encoder.config.hidden_size

        self.projector = ProjectionHead(
            input_dim=hidden_dim,
            projection_dim=projection_dim,
            hidden_dim=projection_hidden_dim,
            dropout=projection_dropout
        )

    def mean_pooling(self, token_embeddings, attention_mask):

        mask = attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()
        ).float()

        summed = torch.sum(
            token_embeddings * mask,
            dim=1
        )

        counts = torch.clamp(
            mask.sum(dim=1),
            min=1e-9
        )

        return summed / counts

    def forward(self, input_ids, attention_mask, token_type_ids=None):

        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)

        h_raw = self.mean_pooling(
            outputs.last_hidden_state,
            attention_mask
        )

        h = F.normalize(
            h_raw,
            p=2,
            dim=-1
        )


        z_raw = self.projector(h)
        z = F.normalize(z_raw, p=2, dim=-1)

        return h, z

    def tokenize(self, texts, device, max_length=128):

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        return {
            k: v.to(device)
            for k, v in encoded.items()
        }

    def set_encoder_trainable(
        self,
        num_unfrozen_layers=6
    ):
        for param in self.encoder.parameters():
            param.requires_grad = False

        layers = self.encoder.encoder.layer

        if num_unfrozen_layers > 0:
            for layer in layers[-num_unfrozen_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        for param in self.projector.parameters():
            param.requires_grad = True

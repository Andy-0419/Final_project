from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


# ============================================
# Mean Pooling
# ============================================

def mean_pooling(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:

    mask = attention_mask.unsqueeze(-1).expand(
        token_embeddings.size()
    ).float()

    summed = torch.sum(
        token_embeddings * mask,
        dim=1,
    )

    counts = torch.clamp(
        mask.sum(dim=1),
        min=1e-9,
    )

    return summed / counts


# ============================================
# Projection Head
# ============================================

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
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                projection_dim,
            ),
        )

    def forward(
            self,
            x: torch.Tensor,
        ) -> torch.Tensor:

            return self.net(x)


# ============================================
# R4 Encoder
# ============================================

class R4Encoder(nn.Module):

    def __init__(
        self,
        model_name: str,
        projection_dim: int = 128,
        projection_dropout: float = 0.0,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_name
        )

        hidden_dim = (
            self.encoder.config.hidden_size
        )

        self.projector = ProjectionHead(
            input_dim=hidden_dim,
            projection_dim=projection_dim,
            hidden_dim=hidden_dim,
            dropout=projection_dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ):

        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        if token_type_ids is not None:
            encoder_kwargs[
                "token_type_ids"
            ] = token_type_ids

        outputs = self.encoder(
            **encoder_kwargs
        )

        h_raw = mean_pooling(
            outputs.last_hidden_state,
            attention_mask,
        )

        # Same as R3-D / corrected R4-A
        h = F.normalize(
            h_raw,
            p=2,
            dim=-1,
        )

        z_raw = self.projector(h)

        z = F.normalize(
            z_raw,
            p=2,
            dim=-1,
        )

        return h, z


# ============================================
# Encoder freezing
# ============================================

def set_encoder_trainable(
    model: R4Encoder,
    trainable: bool,
    num_unfrozen_layers: int,
) -> None:

    # Freeze entire pretrained encoder first
    for parameter in model.encoder.parameters():
        parameter.requires_grad = False

    if not trainable:
        return

    layers = model.encoder.encoder.layer

    if num_unfrozen_layers <= 0:
        raise ValueError(
            "num_unfrozen_layers must be > 0"
        )

    if num_unfrozen_layers > len(layers):
        raise ValueError(
            f"num_unfrozen_layers={num_unfrozen_layers}, "
            f"but encoder has only {len(layers)} layers"
        )

    # Unfreeze only the last N transformer layers
    for layer in layers[-num_unfrozen_layers:]:
        for parameter in layer.parameters():
            parameter.requires_grad = True
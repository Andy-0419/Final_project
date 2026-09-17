from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class R3ModelOutput:
    """
    Outputs needed by the R3 supervised-contrastive experiment.

    h_raw:
        Mean-pooled MiniLM sentence representation before L2 normalization.
        Shape: [batch, hidden_size] (384 for all-MiniLM-L6-v2)

    h:
        L2-normalized encoder representation. This is the closest manual
        equivalent to the normalized SentenceTransformer embedding used by
        the existing R0 baseline, and is the primary clustering feature.

    z_raw:
        Projection-head output before L2 normalization.

    z:
        L2-normalized projection representation used by SupCon.
    """

    h_raw: torch.Tensor
    h: torch.Tensor
    z_raw: torch.Tensor
    z: torch.Tensor


class ProjectionHead(nn.Module):
    """Simple MLP projection head for the first R3 SupCon baseline."""

    def __init__(
        self,
        input_dim: int,
        projection_dim: int = 128,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        hidden_dim = hidden_dim or input_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class R3SupConModel(nn.Module):
    """
    MiniLM + mean pooling + projection head for supervised contrastive learning.

    We intentionally import the pretrained MiniLM checkpoint instead of
    recreating the Transformer architecture by hand. R3 is a fine-tuning
    experiment: the pretrained encoder parameters are the starting point and,
    by default, remain trainable so SupCon can reshape the 384-d encoder space.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        projection_dim: int = 128,
        projection_hidden_dim: int | None = None,
        projection_dropout: float = 0.0,
        train_encoder: bool = True,
        num_unfrozen_layer: int = 2,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_size = int(self.encoder.config.hidden_size)
        self.hidden_size = hidden_size
        self.projection_dim = projection_dim

        self.projector = ProjectionHead(
            input_dim=hidden_size,
            projection_dim=projection_dim,
            hidden_dim=projection_hidden_dim,
            dropout=projection_dropout,
        )

        self.set_encoder_trainable(train_encoder, num_unfrozen_layer)

    @staticmethod
    def mean_pooling(
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Attention-mask-aware mean pooling.

        Padding tokens do not contribute to the sentence representation.
        """
        mask = attention_mask.unsqueeze(-1).to(token_embeddings.dtype)

        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)

        return summed / counts

    def set_encoder_trainable(self, trainable: bool, num_unfrozen_layer: int) -> None:
        """Freeze/unfreeze all pretrained MiniLM parameters."""
        for parameter in self.encoder.parameters():
            parameter.requires_grad = False

        if not trainable:
            return

        layers = self.encoder.encoder.layer

        if num_unfrozen_layer <= 0:
            raise ValueError("num frozen layer must be > 0")

        if num_unfrozen_layer > len(layers):
            raise ValueError(
                f"num_unfrozen_layer={num_unfrozen_layer}, "
                f"but encoder has only {len(layers)} layers"
            )

        for layer in layers[-num_unfrozen_layer:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> R3ModelOutput:
        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        # Some Transformer families use token_type_ids and others do not.
        # MiniLM/BERT accepts them, but keeping this optional makes the wrapper
        # less brittle if the encoder checkpoint is changed later.
        if token_type_ids is not None:
            encoder_kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**encoder_kwargs)

        token_embeddings = outputs.last_hidden_state
        h_raw = self.mean_pooling(token_embeddings, attention_mask)

        # Keep a normalized 384-d representation for fair comparison with the
        # normalized SentenceTransformer embeddings used in R0/R1/R2.
        h = F.normalize(h_raw, p=2, dim=-1)

        # The projector receives the information-rich pooled representation.
        z_raw = self.projector(h_raw)
        z = F.normalize(z_raw, p=2, dim=-1)

        return R3ModelOutput(
            h_raw=h_raw,
            h=h,
            z_raw=z_raw,
            z=z,
        )


def build_r3_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
) -> PreTrainedTokenizerBase:
    """
    Tokenizer paired with the exact pretrained MiniLM checkpoint.

    Tokenization is kept outside the Dataset so it can be performed efficiently
    on whole batches in a collate function / DataLoader.
    """
    return AutoTokenizer.from_pretrained(model_name)


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def sanity_check_model(
    model_name: str = DEFAULT_MODEL_NAME,
    projection_dim: int = 128,
) -> None:
    tokenizer = build_r3_tokenizer(model_name)
    model = R3SupConModel(
        model_name=model_name,
        projection_dim=projection_dim,
        train_encoder=True,
    )
    model.eval()

    texts = [
        "What happened after that?",
        "That sounds like it was really difficult for you.",
    ]

    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = model(**batch)

    assert output.h.shape == (len(texts), model.hidden_size)
    assert output.z.shape == (len(texts), projection_dim)
    assert torch.allclose(
        torch.linalg.vector_norm(output.h, dim=-1),
        torch.ones(len(texts)),
        atol=1e-5,
    )
    assert torch.allclose(
        torch.linalg.vector_norm(output.z, dim=-1),
        torch.ones(len(texts)),
        atol=1e-5,
    )

    print("===== R3 MODEL CHECK =====")
    print("model:", model_name)
    print("encoder hidden size:", model.hidden_size)
    print("projection dim:", model.projection_dim)
    print("h_raw shape:", tuple(output.h_raw.shape))
    print("h shape    :", tuple(output.h.shape))
    print("z_raw shape:", tuple(output.z_raw.shape))
    print("z shape    :", tuple(output.z.shape))
    print("parameters:", count_parameters(model))
    print("model sanity check passed")


if __name__ == "__main__":
    sanity_check_model()

"""Train R4-C: reaction-guided contrastive response representation.

This file intentionally reuses the shared R4 model, loss, and trainer.
R4-C-specific responsibility is limited to:
    1. loading reaction-mined response pairs,
    2. tokenizing the two response views,
    3. constructing the optimizer/config,
    4. calling the shared contrastive trainer.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dialogue_policy.data.r4.C.dataset import ReactionPairDataset
from dialogue_policy.data.r4.loss import SymmetricContrastiveLoss
from dialogue_policy.data.r4.model import (
    R4Encoder,
    set_encoder_trainable,
)
from dialogue_policy.data.r4.trainer import train_contrastive


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TRAIN_PAIR_PATH = Path(
    "dialogue_policy/data/r4/C/reaction_pairs_train_top4.jsonl"
)
VAL_PAIR_PATH = Path(
    "dialogue_policy/data/r4/C/reaction_pairs_val_top4.jsonl"
)
CHECKPOINT_PATH = Path(
    "/content/drive/MyDrive/Final_project/"
    "dialogue_policy/data/r4/B/checkpoints"
)

BATCH_SIZE = 32
EPOCHS = 5

ENCODER_LR = 2e-5
PROJECTOR_LR = 1e-4
WEIGHT_DECAY = 1e-2

TEMPERATURE = 0.07
MAX_LENGTH = 256

PROJECTION_DIM = 128
PROJECTION_DROPOUT = 0.0

TRAIN_ENCODER = True
NUM_UNFROZEN_LAYERS = 6

GRADIENT_CLIP_NORM = 1.0
SEED = 42


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# R4-C collator
# ============================================================

class ReactionPairCollator:
    """Convert (anchor_response, positive_response) pairs to shared R4 views."""

    def __init__(
        self,
        tokenizer,
        max_length: int,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _tokenize(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def __call__(self, batch):
        # ReactionPairDataset currently returns:
        #     (anchor_response, positive_response)
        anchors, positives = zip(*batch)

        return {
            "view1": self._tokenize(list(anchors)),
            "view2": self._tokenize(list(positives)),
        }


# ============================================================
# Optimizer
# ============================================================

def build_optimizer(
    model: R4Encoder,
) -> torch.optim.Optimizer:

    encoder_params = [
        parameter
        for parameter in model.encoder.parameters()
        if parameter.requires_grad
    ]

    projector_params = [
        parameter
        for parameter in model.projector.parameters()
        if parameter.requires_grad
    ]

    param_groups = []

    if encoder_params:
        param_groups.append(
            {
                "params": encoder_params,
                "lr": ENCODER_LR,
                "weight_decay": WEIGHT_DECAY,
            }
        )

    if projector_params:
        param_groups.append(
            {
                "params": projector_params,
                "lr": PROJECTOR_LR,
                "weight_decay": WEIGHT_DECAY,
            }
        )

    return torch.optim.AdamW(param_groups)


# ============================================================
# Main
# ============================================================

def main() -> None:

    set_seed(SEED)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("===== R4-C REACTION-GUIDED TRAINING =====")
    print("device:", device)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    train_dataset = ReactionPairDataset(
        TRAIN_PAIR_PATH
    )

    val_dataset = ReactionPairDataset(
        VAL_PAIR_PATH
    )

    print("train:", train_dataset.summary())
    print("val  :", val_dataset.summary())

    # --------------------------------------------------------
    # Tokenizer / Collator
    #
    # Tokenization belongs here rather than in R4Encoder.
    # This keeps the shared model compatible with R4-B and
    # with the shared trainer's batch contract.
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    collator = ReactionPairCollator(
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        collate_fn=collator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        collate_fn=collator,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = R4Encoder(
        model_name=MODEL_NAME,
        projection_dim=PROJECTION_DIM,
        projection_dropout=PROJECTION_DROPOUT,
    )

    set_encoder_trainable(
        model=model,
        trainable=TRAIN_ENCODER,
        num_unfrozen_layers=NUM_UNFROZEN_LAYERS,
    )

    model.to(device)

    # --------------------------------------------------------
    # Loss / Optimizer
    # --------------------------------------------------------

    criterion = SymmetricContrastiveLoss(
        temperature=TEMPERATURE
    )

    optimizer = build_optimizer(model)

    # --------------------------------------------------------
    # Checkpoint metadata
    # --------------------------------------------------------

    config = {
        "experiment": "R4-C",
        "model_name": MODEL_NAME,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "encoder_lr": ENCODER_LR,
        "projector_lr": PROJECTOR_LR,
        "weight_decay": WEIGHT_DECAY,
        "temperature": TEMPERATURE,
        "max_length": MAX_LENGTH,
        "projection_dim": PROJECTION_DIM,
        "projection_dropout": PROJECTION_DROPOUT,
        "train_encoder": TRAIN_ENCODER,
        "num_unfrozen_layers": NUM_UNFROZEN_LAYERS,
        "gradient_clip_norm": GRADIENT_CLIP_NORM,
        "seed": SEED,
        "train_pair_path": str(TRAIN_PAIR_PATH),
        "val_pair_path": str(VAL_PAIR_PATH),

        # R4-C positive definition
        "positive_signal": (
            "reaction_embedding_top4_knn_"
            "excluding_normalized_exact_duplicates"
        ),
        "reaction_similarity_threshold": None,
        "positives_per_anchor": 4,
    }

    # --------------------------------------------------------
    # Shared R4 training loop
    # --------------------------------------------------------

    train_contrastive(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=EPOCHS,
        checkpoint_path=CHECKPOINT_PATH,
        config=config,
        gradient_clip_norm=GRADIENT_CLIP_NORM,
    )


if __name__ == "__main__":
    main()

"""Train R4-C: reaction-guided contrastive response representation."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from dialogue_policy.data.r4.C.dataset import ReactionPairDataset
from dialogue_policy.data.r4.model import R4Encoder, set_encoder_trainable
from dialogue_policy.data.r4.loss import SymmetricContrastiveLoss


BATCH_SIZE = 32
EPOCHS = 5
ENCODER_LR = 2e-5
PROJECTOR_LR = 1e-4
WEIGHT_DECAY = 1e-2
TEMPERATURE = 0.07
NUM_UNFROZEN_LAYERS = 6
MAX_LENGTH = 256
GRADIENT_CLIP_NORM = 1.0
SEED = 42

TRAIN_PAIR_PATH = "dialogue_policy/data/r4/C/reaction_pairs_train_top4.jsonl"
VAL_PAIR_PATH = "dialogue_policy/data/r4/C/reaction_pairs_val_top4.jsonl"
CHECKPOINT_DIR = "dialogue_policy/data/r4/C/checkpoints"
CHECKPOINT_NAME = "r4_c_best.pt"

MODEL_NAME = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)

PROJECTION_DIM = 128
PROJECTION_DROPOUT = 0.0

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model: R4Encoder) -> torch.optim.Optimizer:
    encoder_params = [
        p for p in model.encoder.parameters() if p.requires_grad
    ]
    projector_params = [
        p for p in model.projector.parameters() if p.requires_grad
    ]

    return torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": ENCODER_LR,
                "weight_decay": WEIGHT_DECAY,
            },
            {
                "params": projector_params,
                "lr": PROJECTOR_LR,
                "weight_decay": WEIGHT_DECAY,
            },
        ]
    )


def forward_pair(model, anchors, positives, device):
    anchor_tokens = model.tokenize(
        anchors,
        device=device,
        max_length=MAX_LENGTH,
    )
    positive_tokens = model.tokenize(
        positives,
        device=device,
        max_length=MAX_LENGTH,
    )

    _, z_anchor = model(**anchor_tokens)
    _, z_positive = model(**positive_tokens)
    return z_anchor, z_positive


def train_one_epoch(model, loader, optimizer, criterion, device) -> float:
    model.train()
    total_loss = 0.0

    for anchors, positives in loader:
        optimizer.zero_grad(set_to_none=True)

        z_anchor, z_positive = forward_pair(
            model, anchors, positives, device
        )
        loss = criterion(z_anchor, z_positive)
        loss.backward()

        clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> float:
    model.eval()
    total_loss = 0.0

    for anchors, positives in loader:
        z_anchor, z_positive = forward_pair(
            model, anchors, positives, device
        )
        loss = criterion(z_anchor, z_positive)
        total_loss += loss.item()

    return total_loss / len(loader)


def save_checkpoint(path, model, optimizer, epoch, train_loss, val_loss):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "config": {
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "encoder_lr": ENCODER_LR,
                "projector_lr": PROJECTOR_LR,
                "weight_decay": WEIGHT_DECAY,
                "temperature": TEMPERATURE,
                "num_unfrozen_layers": NUM_UNFROZEN_LAYERS,
                "max_length": MAX_LENGTH,
                "gradient_clip_norm": GRADIENT_CLIP_NORM,
                "seed": SEED,
                "train_pair_path": TRAIN_PAIR_PATH,
                "val_pair_path": VAL_PAIR_PATH,
                "positive_signal": "next_user_utterance_cosine>=0.70",
                "positives_per_anchor": 4,
            },
        },
        path,
    )


def main() -> None:
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("===== R4-C REACTION-GUIDED TRAINING =====")
    print("device:", device)

    train_dataset = ReactionPairDataset(TRAIN_PAIR_PATH)
    val_dataset = ReactionPairDataset(VAL_PAIR_PATH)

    print("train:", train_dataset.summary())
    print("val  :", val_dataset.summary())

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    model = R4Encoder(
            model_name=MODEL_NAME,
            projection_dim=PROJECTION_DIM,
            projection_dropout=
                PROJECTION_DROPOUT,
        )
    set_encoder_trainable(
            model=model,
            trainable=True,
            num_unfrozen_layers=
                NUM_UNFROZEN_LAYERS,
        )
    model.to(device)

    trainable_encoder = sum(
        p.numel() for p in model.encoder.parameters() if p.requires_grad
    )
    trainable_projector = sum(
        p.numel() for p in model.projector.parameters() if p.requires_grad
    )
    print("trainable encoder params:", f"{trainable_encoder:,}")
    print("trainable projector params:", f"{trainable_projector:,}")

    # Keep the spelling used by the existing shared R4 loss implementation.
    criterion = (
            SymmetricContrastiveLoss(
                temperature=TEMPERATURE
            )
        )
    optimizer = build_optimizer(model)

    checkpoint_dir = Path(CHECKPOINT_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / CHECKPOINT_NAME

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = math.inf

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss = evaluate(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"[epoch {epoch}/{EPOCHS}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss,
            )
            print("best checkpoint saved:", checkpoint_path)

    history_path = checkpoint_dir / "r4_c_history.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print("best val loss:", f"{best_val_loss:.4f}")
    print("history saved:", history_path)


if __name__ == "__main__":
    main()

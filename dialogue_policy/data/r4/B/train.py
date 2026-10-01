from pathlib import Path

import torch

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from dialogue_policy.data.r4.model import (
    R4Encoder,
    set_encoder_trainable,
)

from dialogue_policy.data.r4.loss import (
    SymmetricContrastiveLoss,
)

from dialogue_policy.data.r4.trainer import (
    train_contrastive,
)

from dialogue_policy.data.r4.B.dataset import (
    R4BDataset,
)


# ============================================
# Config
# ============================================

MODEL_NAME = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)

MAX_LENGTH = 256

BATCH_SIZE = 32
EPOCHS = 5

ENCODER_LR = 2e-5
PROJECTOR_LR = 1e-4

WEIGHT_DECAY = 1e-2

TEMPERATURE = 0.07

PROJECTION_DIM = 128
PROJECTION_DROPOUT = 0.0

NUM_UNFROZEN_LAYERS = 6

GRADIENT_CLIP_NORM = 1.0

CHECKPOINT_PATH = Path(
    "/content/drive/MyDrive/Final_project/"
    "dialogue_policy/data/r4/B/checkpoints"
)


# ============================================
# Collator
# ============================================

class R4BCollator:

    def __init__(
        self,
        tokenizer,
        max_length: int,
    ):

        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(
        self,
        batch,
    ):

        originals = [
            sample["original_response"]
            for sample in batch
        ]

        augmented = [
            sample["augmented_response"]
            for sample in batch
        ]

        view1 = self.tokenizer(
            originals,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        view2 = self.tokenizer(
            augmented,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "view1": view1,
            "view2": view2,
        }


# ============================================
# Main
# ============================================

def main():

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    # ----------------------------------------
    # Tokenizer
    # ----------------------------------------

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )

    # ----------------------------------------
    # Dataset
    # ----------------------------------------

    train_dataset = R4BDataset(
        split="train",
    )

    val_dataset = R4BDataset(
        split="val",
    )

    print(
        "Train samples:",
        len(train_dataset),
    )

    print(
        "Val samples:",
        len(val_dataset),
    )

    collator = R4BCollator(
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator,
        drop_last=False,
    )

    # ----------------------------------------
    # Model
    # ----------------------------------------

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

    # ----------------------------------------
    # Loss
    # ----------------------------------------

    criterion = (
        SymmetricContrastiveLoss(
            temperature=TEMPERATURE
        )
    )

    # ----------------------------------------
    # Optimizer
    # ----------------------------------------

    optimizer = torch.optim.AdamW(
        [
            {
                "params":
                    model.encoder.parameters(),

                "lr":
                    ENCODER_LR,
            },
            {
                "params":
                    model.projector.parameters(),

                "lr":
                    PROJECTOR_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    # ----------------------------------------
    # Config saved into checkpoint
    # ----------------------------------------

    config = {
        "experiment": "R4-B",

        "model_name":
            MODEL_NAME,

        "batch_size":
            BATCH_SIZE,

        "epochs":
            EPOCHS,

        "encoder_lr":
            ENCODER_LR,

        "projector_lr":
            PROJECTOR_LR,

        "weight_decay":
            WEIGHT_DECAY,

        "temperature":
            TEMPERATURE,

        "projection_dim":
            PROJECTION_DIM,

        "projection_dropout":
            PROJECTION_DROPOUT,

        "num_unfrozen_layers":
            NUM_UNFROZEN_LAYERS,

        "gradient_clip_norm":
            GRADIENT_CLIP_NORM,

        "positive_definition":
            "original-paraphrase",

        "semantic_threshold":
            0.7,
    }

    # ----------------------------------------
    # Train
    # ----------------------------------------

    train_contrastive(
        model=model,

        train_loader=train_loader,
        val_loader=val_loader,

        optimizer=optimizer,
        criterion=criterion,

        device=device,

        epochs=EPOCHS,

        checkpoint_path=
            CHECKPOINT_PATH,

        config=config,

        gradient_clip_norm=
            GRADIENT_CLIP_NORM,
    )


if __name__ == "__main__":
    main()
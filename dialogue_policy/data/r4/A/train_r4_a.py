import os

import torch
from torch.utils.data import DataLoader
import math
from tqdm import tqdm

from dialogue_policy.data.r4.A.dataset import build_r4_datasets
from dialogue_policy.data.r4.A.model import R4Encoder
from dialogue_policy.data.r4.A.loss import SimCSELoss

BATCH_SIZE = 32
EPOCHS = 5

ENCODER_LR = 2e-5
PROJECTOR_LR = 1e-4

WEIGHT_DECAY = 1e-2
TEMPERATURE = 0.07

NUM_UNFROZEN_LAYERS = 6

MAX_LENGTH = 256
SEED = 42

JSONL_PATH = (
    "dialogue_policy/data/processed/"
    "esconv_interactions.jsonl"
)

CHECKPOINT_DIR = (
    "/content/drive/MyDrive/Final_project/"
    "dialogue_policy/data/r4/checkpoints"
)

def count_parameter(model):
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print(f"Total params     : {total:,}")
    print(f"Trainable params : {trainable:,}")

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
):
    model.train()

    total_loss = 0.0

    progress_bar = tqdm(
        loader,
        desc="Training"
    )

    for responses in progress_bar:

        tokens = model.tokenize(
            responses,
            device=device,
            max_length=MAX_LENGTH
        )

        _, z1 = model(**tokens)
        _, z2 = model(**tokens)

        loss = criterion(z1, z2)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return total_loss / len(loader)

@torch.no_grad()
def evaluate_simcse_loss(
    model,
    loader,
    criterion,
    device
):

    model.train()

    total_loss = 0.0

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    progress_bar = tqdm(
        loader,
        desc="Validation"
    )

    for responses in progress_bar:

        tokens = model.tokenize(
            responses,
            device=device,
            max_length=MAX_LENGTH
        )

        _, z1 = model(**tokens)
        _, z2 = model(**tokens)

        loss = criterion(z1, z2)

        total_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return total_loss / len(loader)


def main():

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("===== R4-A TRAINING =====")
    print("device:", device)
    print("jsonl :", JSONL_PATH)

    train_dataset, val_dataset, test_dataset = (
        build_r4_datasets(JSONL_PATH)
    )

    print("train:", train_dataset.summary())
    print("val  :", val_dataset.summary())
    print("test :", test_dataset.summary())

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

    # ========================================
    # Model
    # ========================================

    model = R4Encoder(
        projection_dim=128,
        projection_hidden_dim=None,
        projection_dropout=0.0,
    )

    model.set_encoder_trainable(
        num_unfrozen_layers=NUM_UNFROZEN_LAYERS
    )

    model.to(device)

    count_parameter(model)

    # ========================================
    # Loss
    # ========================================

    criterion = SimCSELoss(
        temperature=TEMPERATURE

    )

    # ========================================
    # Optimizer
    # ========================================

    encoder_params = [
        p
        for p in model.encoder.parameters()
        if p.requires_grad
    ]

    projector_params = [
        p
        for p in model.projector.parameters()
        if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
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

    os.makedirs(
        CHECKPOINT_DIR,
        exist_ok=True,
    )

    best_val_loss = math.inf

    best_checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        "r4_a_best.pt",
    )

    # ========================================
    # Training
    # ========================================

    for epoch in range(1, EPOCHS + 1):

        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device
        )

        val_loss = evaluate_simcse_loss(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"[epoch {epoch}/{EPOCHS}] "
            f"train_loss={train_loss:.4f}"
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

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
                        "num_unfrozen_layers":
                            NUM_UNFROZEN_LAYERS,
                        "max_length": MAX_LENGTH,
                        "jsonl_path": JSONL_PATH,
                    },
                },
                best_checkpoint_path,
            )
        
            print(
                "checkpoint saved:",
                best_checkpoint_path,
            )

    print("\n===== R4-A TRAINING FINISHED =====")
    print(f"best val loss: {best_val_loss:.4f}")
    print("best checkpoint:", best_checkpoint_path)


if __name__ == "__main__":
    main()
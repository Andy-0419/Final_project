from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

# ============================================
# Utilities
# ============================================

def move_tokens_to_device(
    tokens: dict,
    device: torch.device,
):

    return {
        key: value.to(device)
        for key, value in tokens.items()
    }


def count_trainable_parameters(
    module: nn.Module,
):

    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad
    )


# ============================================
# Train epoch
# ============================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    gradient_clip_norm: float | None = 1.0,
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc="Train",
    )

    for batch in progress:

        view1 = move_tokens_to_device(
            batch["view1"],
            device,
        )

        view2 = move_tokens_to_device(
            batch["view2"],
            device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        _, z1 = model(**view1)
        _, z2 = model(**view2)

        loss = criterion(
            z1,
            z2,
        )

        loss.backward()

        if gradient_clip_norm is not None:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                gradient_clip_norm,
            )

        optimizer.step()

        batch_size = z1.size(0)

        total_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return (
        total_loss
        / total_samples
    )


# ============================================
# Validation
# ============================================

@torch.no_grad()
def validate_epoch(
    model,
    loader,
    criterion,
    device,
):

    # Important:
    # For R4-B the two views are actual
    # different texts, so dropout does not
    # need to remain active during validation.
    model.eval()

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc="Val",
    )

    for batch in progress:

        view1 = move_tokens_to_device(
            batch["view1"],
            device,
        )

        view2 = move_tokens_to_device(
            batch["view2"],
            device,
        )

        _, z1 = model(**view1)
        _, z2 = model(**view2)

        loss = criterion(
            z1,
            z2,
        )

        batch_size = z1.size(0)

        total_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size

    return (
        total_loss
        / total_samples
    )


# ============================================
# Save checkpoint
# ============================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    val_loss,
    path: Path,
    config: dict,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "val_loss": val_loss,

            "config": config,
        },
        path,
    )


# ============================================
# Full training
# ============================================

def train_contrastive(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs: int,
    checkpoint_path: Path,
    config: dict,
    gradient_clip_norm: float | None = 1.0,
):

    best_val_loss = float("inf")

    print()
    print(
        "Trainable encoder:",
        count_trainable_parameters(
            model.encoder
        ),
    )

    print(
        "Trainable projector:",
        count_trainable_parameters(
            model.projector
        ),
    )

    print()

    for epoch in range(
        1,
        epochs + 1,
    ):

        print(
            f"===== EPOCH "
            f"{epoch}/{epochs} ====="
        )

        train_loss = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            gradient_clip_norm=
                gradient_clip_norm,
        )

        val_loss = validate_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
        )

        print(
            f"Train loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Val loss  : "
            f"{val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                path=checkpoint_path,
                config=config,
            )

            print(
                "Saved best checkpoint:",
                checkpoint_path,
            )

        print()

    print(
        "Best val loss:",
        f"{best_val_loss:.4f}",
    )
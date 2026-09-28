"""
R3 supervised-contrastive trainer.

Flow
----
ESConv JSONL
    -> R3ContrastiveDataset
    -> R3BalancedBatchSampler
    -> DataLoader
    -> batch tokenizer
    -> R3SupConModel
    -> SupervisedContrastiveLoss
    -> optimizer step

Notes
-----
- TRAIN uses the balanced batch sampler so every anchor has positives.
- VAL also uses a balanced sampler when computing validation SupCon loss.
  This is only for model selection/checkpointing.
- Later embedding extraction / clustering should use the natural split order
  instead of balanced oversampling.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from .dataset import (
    R3ContrastiveDataset,
    build_r3_datasets,
)
from .loss import SupervisedContrastiveLoss
from .model import (
    R3SupConModel,
    build_r3_tokenizer,
)
from .sampler import R3BalancedBatchSampler


@dataclass
class R3TrainConfig:
    jsonl_path: str

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    samples_per_strategy: int = 4
    strategies_per_batch: int | None = None

    max_length: int = 256
    num_workers: int = 0

    projection_dim: int = 128
    projection_hidden_dim: int | None = None
    projection_dropout: float = 0.0

    epochs: int = 5
    encoder_lr: float = 2e-5
    projector_lr: float = 1e-4
    weight_decay: float = 1e-2
    temperature: float = 0.07
    gradient_clip_norm: float | None = 1.0
    train_encoder: bool = True
    num_unfrozen_layers: int = 6

    seed: int = 42
    checkpoint_dir: str = "dialogue_policy/data/r3/checkpoints"
    checkpoint_name: str = "r3_d_best.pt"


class R3BatchCollator:
    """
    Convert raw dataset items into one tokenized training batch.

    Dataset:
        text + strategy label

    Collator:
        batch tokenization + labels tensor
    """

    def __init__(
        self,
        tokenizer,
        max_length: int = 256,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(
        self,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:

        texts = [item["text"] for item in items]

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = torch.tensor(
            [item["label"] for item in items],
            dtype=torch.long,
        )

        return {
            **encoded,
            "labels": labels,
            "texts": texts,
            "strategies": [item["strategy"] for item in items],
            "conv_ids": [item["conv_id"] for item in items],
            "turn_ids": [item["turn_id"] for item in items],
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_r3_loaders(
    train_dataset: R3ContrastiveDataset,
    val_dataset: R3ContrastiveDataset,
    tokenizer,
    samples_per_strategy: int = 4,
    strategies_per_batch: int | None = None,
    max_length: int = 256,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[
    DataLoader,
    DataLoader,
    R3BalancedBatchSampler,
    R3BalancedBatchSampler,
]:

    collator = R3BatchCollator(
        tokenizer=tokenizer,
        max_length=max_length,
    )

    train_sampler = R3BalancedBatchSampler(
        dataset=train_dataset,
        samples_per_strategy=samples_per_strategy,
        strategies_per_batch=strategies_per_batch,
        seed=seed,
    )

    val_sampler = R3BalancedBatchSampler(
        dataset=val_dataset,
        samples_per_strategy=samples_per_strategy,
        strategies_per_batch=strategies_per_batch,
        seed=seed + 10_000,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_loader,
        val_loader,
        train_sampler,
        val_sampler,
    )


def build_optimizer(
    model: R3SupConModel,
    encoder_lr: float,
    projector_lr: float,
    weight_decay: float,
) -> AdamW:

    encoder_params = [
        p for p in model.encoder.parameters()
        if p.requires_grad
    ]

    projector_params = [
        p for p in model.projector.parameters()
        if p.requires_grad
    ]

    if not projector_params:
        raise ValueError(
            "No trainable projector parameters found."
        )

    groups = []

    if encoder_params:
        groups.append({
            "params": encoder_params,
            "lr": encoder_lr,
            "weight_decay": weight_decay,
            "name": "encoder",
        })

    groups.append({
        "params": projector_params,
        "lr": projector_lr,
        "weight_decay": weight_decay,
        "name": "projector",
    })

    return AdamW(groups)


def _move_model_inputs_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:

    labels = batch["labels"].to(
        device,
        non_blocking=True,
    )

    model_inputs = {}

    for key in (
        "input_ids",
        "attention_mask",
        "token_type_ids",
    ):
        if key in batch:
            model_inputs[key] = batch[key].to(
                device,
                non_blocking=True,
            )

    return model_inputs, labels


def train_one_epoch(
    model: R3SupConModel,
    loader: DataLoader,
    sampler: R3BalancedBatchSampler,
    criterion: SupervisedContrastiveLoss,
    optimizer: AdamW,
    device: torch.device,
    epoch: int,
    gradient_clip_norm: float | None = 1.0,
    log_every: int = 50,
) -> float:

    model.train()
    sampler.set_epoch(epoch)

    running_loss = 0.0

    for step, batch in enumerate(loader, start=1):
        model_inputs, labels = _move_model_inputs_to_device(
            batch,
            device,
        )

        optimizer.zero_grad(set_to_none=True)

        output = model(**model_inputs)

        loss = criterion(
            output.z,
            labels,
        )

        loss.backward()

        if gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip_norm,
            )

        optimizer.step()

        running_loss += float(loss.detach())

        if log_every > 0 and step % log_every == 0:
            print(
                f"[train] epoch={epoch + 1} "
                f"step={step}/{len(loader)} "
                f"loss={running_loss / step:.4f}"
            )

    return running_loss / len(loader)


@torch.no_grad()
def evaluate_supcon_loss(
    model: R3SupConModel,
    loader: DataLoader,
    sampler: R3BalancedBatchSampler,
    criterion: SupervisedContrastiveLoss,
    device: torch.device,
    epoch: int,
) -> float:

    model.eval()
    sampler.set_epoch(epoch)

    running_loss = 0.0

    for batch in loader:
        model_inputs, labels = _move_model_inputs_to_device(
            batch,
            device,
        )

        output = model(**model_inputs)

        loss = criterion(
            output.z,
            labels,
        )

        running_loss += float(loss.detach())

    return running_loss / len(loader)


def save_checkpoint(
    path: str | Path,
    model: R3SupConModel,
    optimizer: AdamW,
    epoch: int,
    train_loss: float,
    val_loss: float,
    strategy_to_id: dict[str, int],
    config: R3TrainConfig,
) -> None:

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "strategy_to_id": strategy_to_id,
            "config": asdict(config),
        },
        path,
    )


def train_r3(
    config: R3TrainConfig,
    model: R3SupConModel | None = None,
) -> dict[str, list[float]]:

    set_seed(config.seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("===== R3 TRAINING =====")
    print("device:", device)

    train_dataset, val_dataset, _ = build_r3_datasets(
        config.jsonl_path
    )

    tokenizer = build_r3_tokenizer(
        config.model_name
    )

    train_loader, val_loader, train_sampler, val_sampler = (
        build_r3_loaders(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            tokenizer=tokenizer,
            samples_per_strategy=config.samples_per_strategy,
            strategies_per_batch=config.strategies_per_batch,
            max_length=config.max_length,
            num_workers=config.num_workers,
            seed=config.seed,
        )
    )

    if model is None:
        model = R3SupConModel(
            model_name=config.model_name,
            projection_dim=config.projection_dim,
            projection_hidden_dim=config.projection_hidden_dim,
            projection_dropout=config.projection_dropout,
            train_encoder=config.train_encoder,
            num_unfrozen_layer=config.num_unfrozen_layers
        )

    model.to(device)

    criterion = SupervisedContrastiveLoss(
        temperature=config.temperature
    )

    optimizer = build_optimizer(
        model=model,
        encoder_lr=config.encoder_lr,
        projector_lr=config.projector_lr,
        weight_decay=config.weight_decay,
    )

    print("train dataset:", train_dataset.summary())
    print("train sampler:", train_sampler.summary())
    print("val sampler:", val_sampler.summary())

    trainable_encoder = sum(
        p.numel()
        for p in model.encoder.parameters()
        if p.requires_grad
    )

    trainable_projector = sum(
        p.numel()
        for p in model.projector.parameters()
        if p.requires_grad
    )

    print("trainable encoder params:", trainable_encoder)
    print("trainable projector params:", trainable_projector)

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    best_val_loss = math.inf

    checkpoint_path = (
        Path(config.checkpoint_dir)
        / config.checkpoint_name
    )

    for epoch in range(config.epochs):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            sampler=train_sampler,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            gradient_clip_norm=config.gradient_clip_norm,
        )

        val_loss = evaluate_supcon_loss(
            model=model,
            loader=val_loader,
            sampler=val_sampler,
            criterion=criterion,
            device=device,
            epoch=epoch,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"[epoch {epoch + 1}/{config.epochs}] "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                strategy_to_id=train_dataset.strategy_to_id,
                config=config,
            )

            print(
                f"best checkpoint saved: "
                f"{checkpoint_path}"
            )

    history_path = (
        Path(config.checkpoint_dir)
        / "r3_history.json"
    )

    history_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with history_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            history,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("training finished")
    print("best val loss:", best_val_loss)

    return history


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "jsonl_path",
        type=str,
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--samples-per-strategy",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--strategies-per-batch",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    config = R3TrainConfig(
        jsonl_path=args.jsonl_path,
        epochs=args.epochs,
        samples_per_strategy=args.samples_per_strategy,
        strategies_per_batch=args.strategies_per_batch,
    )

    train_r3(config)

"""
r3_representation.py

Load the best R3 SupCon checkpoint and extract representations from
agent_response only.

Outputs (default: dialogue_policy/data/embeddings):
    r3_h_train.npy
    r3_z_train.npy
    r3_h_val.npy
    r3_z_val.npy
    r3_h_test.npy
    r3_z_test.npy

The sample order within each split is exactly the same as the order in
esconv_interactions.jsonl after filtering by that split, so the saved arrays
remain aligned with strategy labels loaded from the same JSONL file.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from dialogue_policy.data.r3.model import (
    R3SupConModel,
    build_r3_tokenizer,
)


DEFAULT_CHECKPOINT = (
    "dialogue_policy/data/r3/checkpoints/r3_d_best.pt"
)

DEFAULT_JSONL = (
    "dialogue_policy/data/processed/esconv_interactions.jsonl"
)

DEFAULT_OUTPUT_DIR = (
    "dialogue_policy/data/embeddings"
)


def load_responses_by_split(
    jsonl_path: str | Path,
) -> dict[str, list[str]]:
    """
    Read agent_response values from the processed ESConv JSONL.

    No balanced sampling is used here. Representation extraction must preserve
    the original dataset distribution and sample order.
    """
    splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    with Path(jsonl_path).open(
        "r",
        encoding="utf-8",
    ) as f:
        for line in f:
            sample = json.loads(line)

            split = sample.get("split")
            if split not in splits:
                continue

            response = sample.get("agent_response", "").strip()
            if not response:
                raise ValueError(
                    "Found an empty agent_response in "
                    f"split={split}"
                )

            splits[split].append(response)

    for split, responses in splits.items():
        if not responses:
            raise ValueError(
                f"No responses found for split='{split}'"
            )

    return splits


def _build_model_from_checkpoint(
    checkpoint: dict,
) -> R3SupConModel:
    """
    Reconstruct R3SupConModel using hyperparameters saved by trainer.py.

    Only constructor arguments actually supported by the current local
    R3SupConModel are passed. This makes the loader tolerant of later additions
    such as num_unfrozen_layers: trainability settings do not affect inference,
    while the learned weights are restored from state_dict.
    """
    config = checkpoint.get("config", {})

    candidates = {
        "model_name": config.get(
            "model_name",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        "projection_dim": config.get(
            "projection_dim",
            128,
        ),
        "projection_hidden_dim": config.get(
            "projection_hidden_dim",
            None,
        ),
        "projection_dropout": config.get(
            "projection_dropout",
            0.0,
        ),
        # Inference does not need trainable encoder parameters.
        "train_encoder": False,
    }

    signature = inspect.signature(
        R3SupConModel.__init__
    )

    model_kwargs = {
        key: value
        for key, value in candidates.items()
        if key in signature.parameters
    }

    model = R3SupConModel(**model_kwargs)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    return model


def load_r3_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[R3SupConModel, object, dict]:
    """
    Load the trained R3 model and its matching tokenizer.
    """
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = _build_model_from_checkpoint(
        checkpoint
    )

    model.to(device)
    model.eval()

    config = checkpoint.get("config", {})
    model_name = config.get(
        "model_name",
        "sentence-transformers/all-MiniLM-L6-v2",
    )

    tokenizer = build_r3_tokenizer(
        model_name
    )

    return model, tokenizer, checkpoint


@torch.no_grad()
def encode_responses(
    responses: list[str],
    model: R3SupConModel,
    tokenizer,
    device: torch.device,
    batch_size: int = 64,
    max_length: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return:
        h: normalized encoder representation [N, 384]
        z: normalized projection representation [N, projection_dim]
    """
    h_batches = []
    z_batches = []

    for start in range(
        0,
        len(responses),
        batch_size,
    ):
        batch_texts = responses[
            start : start + batch_size
        ]

        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        model_inputs = {
            key: value.to(device)
            for key, value in encoded.items()
            if key in {
                "input_ids",
                "attention_mask",
                "token_type_ids",
            }
        }

        output = model(**model_inputs)

        h_batches.append(
            output.h.detach().cpu().numpy()
        )

        z_batches.append(
            output.z.detach().cpu().numpy()
        )

    h = np.concatenate(
        h_batches,
        axis=0,
    ).astype(np.float32)

    z = np.concatenate(
        z_batches,
        axis=0,
    ).astype(np.float32)

    return h, z


def extract_r3_representations(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    jsonl_path: str | Path = DEFAULT_JSONL,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = 64,
    max_length: int = 256,
) -> dict[str, dict[str, tuple[int, ...]]]:

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("===== R3 REPRESENTATION EXTRACTION =====")
    print("device     :", device)
    print("checkpoint :", checkpoint_path)
    print("jsonl      :", jsonl_path)
    print("output dir :", output_dir)

    responses_by_split = load_responses_by_split(
        jsonl_path
    )

    model, tokenizer, checkpoint = load_r3_checkpoint(
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print(
        "checkpoint epoch:",
        checkpoint.get("epoch"),
    )
    print(
        "checkpoint val_loss:",
        checkpoint.get("val_loss"),
    )

    results = {}

    for split in (
        "train",
        #"val",
        #"test",
    ):
        responses = responses_by_split[split]

        print(
            f"\n[{split}] "
            f"responses={len(responses)}"
        )

        h, z = encode_responses(
            responses=responses,
            model=model,
            tokenizer=tokenizer,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
        )

        h_path = output_dir / f"r3_c_h_{split}.npy"
        z_path = output_dir / f"r3_c_z_{split}.npy"

        np.save(
            h_path,
            h,
        )

        np.save(
            z_path,
            z,
        )

        print(
            f"h: {h.shape} -> {h_path}"
        )
        print(
            f"z: {z.shape} -> {z_path}"
        )

        results[split] = {
            "h_shape": h.shape,
            "z_shape": z.shape,
        }

    print("\nR3 representation extraction finished.")

    return results


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
    )

    parser.add_argument(
        "--jsonl",
        type=str,
        default=DEFAULT_JSONL,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
    )

    args = parser.parse_args()

    extract_r3_representations(
        checkpoint_path=args.checkpoint,
        jsonl_path=args.jsonl,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()

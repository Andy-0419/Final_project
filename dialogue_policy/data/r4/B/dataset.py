from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset

# ============================================
# Config
# ============================================

DATA_DIR = Path(
    "dialogue_policy/data/r4/B/augmented"
)


# ============================================
# Load augmentation
# ============================================


def load_augmented_pairs(
    path: Path,
) -> list[dict]:

    pairs = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:

            if not line.strip():
                continue

            pairs.append(
                json.loads(line)
            )

    return pairs


# ============================================
# Dataset
# ============================================

class R4BDataset(Dataset):

    def __init__(
        self,
        split: str,
    ):

        if split not in {
            "train",
            "val"
        }:
            raise ValueError(
                f"Invalid split: {split}"
            )

        self.split = split

        path = (
            DATA_DIR
            / f"{split}_pairs_filtered.jsonl"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Filtered pair file not found: {path}\n"
                "Run filter_pairs.py first."
            )

        self.samples = []

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:

            for line_number, line in enumerate(
                f,
                start=1,
            ):

                if not line.strip():
                    continue

                sample = json.loads(
                    line
                )

                self._validate_sample(
                    sample,
                    line_number,
                )

                self.samples.append(
                    sample
                )

        print(
            f"Loaded R4-B {split}: "
            f"{len(self.samples)} pairs"
        )

    def _validate_sample(
        self,
        sample: dict,
        line_number: int,
    ):

        required = {
            "conv_id",
            "turn_id",
            "split",
            "original_response",
            "augmented_response",
            "similarity",
        }

        missing = (
            required
            - sample.keys()
        )

        if missing:

            raise ValueError(
                f"Missing fields at "
                f"line={line_number}: "
                f"{missing}"
            )

        if (
            sample["split"]
            != self.split
        ):

            raise ValueError(
                f"Split mismatch at "
                f"line={line_number}: "
                f"{sample['split']}"
            )

        if not (
            sample[
                "original_response"
            ].strip()
        ):
            raise ValueError(
                f"Empty original_response "
                f"at line={line_number}"
            )

        if not (
            sample[
                "augmented_response"
            ].strip()
        ):
            raise ValueError(
                f"Empty augmented_response "
                f"at line={line_number}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(
        self,
        index: int,
    ):

        sample = (
            self.samples[index]
        )

        return {
            "original_response":
                sample[
                    "original_response"
                ],

            "augmented_response":
                sample[
                    "augmented_response"
                ],

            "conv_id":
                sample[
                    "conv_id"
                ],

            "turn_id":
                sample[
                    "turn_id"
                ],

            "similarity":
                sample[
                    "similarity"
                ],
        }
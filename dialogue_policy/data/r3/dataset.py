from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset


class R3ContrastiveDataset(Dataset):
    """
    Dataset for the R3 supervised-contrastive representation experiment.

    Each item contains only the information needed for the representation
    learning stage:

        agent_response + strategy label

    Positive/negative pairs are intentionally NOT pre-generated here.
    SupCon will construct those relationships inside each batch from the
    integer strategy labels.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        split: str,
        strategy_to_id: dict[str, int] | None = None,
        drop_missing_strategy: bool = True,
    ) -> None:
        self.jsonl_path = Path(jsonl_path)
        self.split = split
        self.drop_missing_strategy = drop_missing_strategy

        if not self.jsonl_path.exists():
            raise FileNotFoundError(
                f"R3 dataset file not found: {self.jsonl_path}"
            )

        self.samples = self._load_samples()

        if not self.samples:
            raise ValueError(
                f"No usable R3 samples found for split='{self.split}'"
            )

        # Mapping should normally be built from TRAIN and then reused for
        # val/test to keep class ids identical across all splits.
        if strategy_to_id is None:
            self.strategy_to_id = self._build_strategy_mapping(self.samples)
        else:
            self.strategy_to_id = dict(strategy_to_id)

        self.id_to_strategy = {
            idx: strategy
            for strategy, idx in self.strategy_to_id.items()
        }

        self._validate_strategy_mapping()

    def _load_samples(self) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                sample = json.loads(line)

                if sample.get("split") != self.split:
                    continue

                response = str(sample.get("agent_response", "")).strip()
                strategy = sample.get("strategy")

                if not response:
                    continue

                if strategy in (None, ""):
                    if self.drop_missing_strategy:
                        continue
                    raise ValueError(
                        "Missing strategy label at "
                        f"line={line_number}, split='{self.split}'"
                    )

                samples.append(
                    {
                        "agent_response": response,
                        "strategy": str(strategy),
                        "conv_id": str(sample.get("conv_id", "")),
                        "turn_id": sample.get("turn_id"),
                    }
                )

        return samples

    @staticmethod
    def _build_strategy_mapping(
        samples: list[dict[str, Any]],
    ) -> dict[str, int]:
        # Sorting makes the mapping deterministic across repeated runs.
        strategies = sorted({sample["strategy"] for sample in samples})

        return {
            strategy: idx
            for idx, strategy in enumerate(strategies)
        }

    def _validate_strategy_mapping(self) -> None:
        unknown = sorted(
            {
                sample["strategy"]
                for sample in self.samples
                if sample["strategy"] not in self.strategy_to_id
            }
        )

        if unknown:
            raise ValueError(
                "Found strategies not present in strategy_to_id: "
                f"{unknown}. Build the mapping from the train split and "
                "reuse it for val/test."
            )

        ids = sorted(self.strategy_to_id.values())
        expected = list(range(len(ids)))

        if ids != expected:
            raise ValueError(
                "strategy_to_id values must be contiguous integers "
                f"starting at 0. Got: {ids}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        strategy = sample["strategy"]

        return {
            "text": sample["agent_response"],
            "label": self.strategy_to_id[strategy],
            "strategy": strategy,
            # Keep these only for debugging / later qualitative inspection.
            "conv_id": sample["conv_id"],
            "turn_id": sample["turn_id"],
        }

    def strategy_counts(self) -> Counter:
        return Counter(sample["strategy"] for sample in self.samples)

    def label_counts(self) -> Counter:
        return Counter(
            self.strategy_to_id[sample["strategy"]]
            for sample in self.samples
        )

    def summary(self) -> dict[str, Any]:
        counts = self.strategy_counts()

        return {
            "split": self.split,
            "num_samples": len(self),
            "num_strategies": len(self.strategy_to_id),
            "strategy_to_id": dict(self.strategy_to_id),
            "strategy_counts": dict(counts),
        }


def build_r3_datasets(
    jsonl_path: str | Path,
) -> tuple[
    R3ContrastiveDataset,
    R3ContrastiveDataset,
    R3ContrastiveDataset,
]:
    """
    Convenience builder that guarantees a single label mapping.

    The mapping is learned from TRAIN only, then reused by val/test.
    This prevents accidental class-id mismatch between splits.
    """

    train_dataset = R3ContrastiveDataset(
        jsonl_path=jsonl_path,
        split="train",
    )

    mapping = train_dataset.strategy_to_id

    val_dataset = R3ContrastiveDataset(
        jsonl_path=jsonl_path,
        split="val",
        strategy_to_id=mapping,
    )

    test_dataset = R3ContrastiveDataset(
        jsonl_path=jsonl_path,
        split="test",
        strategy_to_id=mapping,
    )

    return train_dataset, val_dataset, test_dataset


def sanity_check_r3_dataset(dataset: R3ContrastiveDataset) -> None:
    assert len(dataset) > 0

    for item in dataset:
        assert isinstance(item["text"], str)
        assert item["text"].strip()
        assert isinstance(item["label"], int)
        assert 0 <= item["label"] < len(dataset.strategy_to_id)
        assert item["strategy"] in dataset.strategy_to_id

    print(f"[R3 dataset] split={dataset.split}")
    print(f"samples={len(dataset)}")
    print(f"strategies={len(dataset.strategy_to_id)}")
    print("strategy_to_id:", dataset.strategy_to_id)
    print("strategy_counts:", dict(dataset.strategy_counts()))
    print("sanity check passed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl_path", type=str)
    args = parser.parse_args()

    train_ds, val_ds, test_ds = build_r3_datasets(args.jsonl_path)

    for ds in (train_ds, val_ds, test_ds):
        sanity_check_r3_dataset(ds)

    print("\n===== SAMPLE =====")
    print(train_ds[0])

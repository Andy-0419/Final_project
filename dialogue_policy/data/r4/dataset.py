from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset

class R4Dataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        split: str
    ) -> None:

        self.jsonl_path = Path(jsonl_path)
        self.split = split

        if not self.jsonl_path.exists():
            raise FileNotFoundError(
                f"R4 dataset file not found: {self.jsonl_path}"
            )

        self.responses = self._load_responses()

        if not self.responses:
            raise ValueError(
                f"No usable R4 samples found for split='{self.split}'"
            )

    def _load_responses(self) -> list[str]:

        responses = []

        with self.jsonl_path.open(
            "r",
            encoding="utf-8",
        ) as f:

            for line_number, line in enumerate(f, start=1):

                if not line.strip():
                    continue

                sample = json.loads(line)

                if sample.get("split") != self.split:
                    continue

                response = str(
                    sample.get("agent_response", "")
                ).strip()

                if not response:
                    raise ValueError(
                        "Empty agent_response found at "
                        f"line={line_number}, "
                        f"split='{self.split}'"
                    )

                responses.append(response)

        return responses

    def __len__(self):
        return len(self.responses)

    def __getitem__(self, idx):
        return self.responses[idx]

    def summary(self):
        return {
            "split": self.split,
            "num_samples": len(self.responses),
        }


def build_r4_datasets(
    jsonl_path: str | Path,
):
    train_dataset = R4Dataset(
        jsonl_path, 
        split="train"
    )

    val_dataset = R4Dataset(
        jsonl_path,
        split="val"
    )

    test_dataset = R4Dataset(
        jsonl_path,
        split="test"
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset
    )
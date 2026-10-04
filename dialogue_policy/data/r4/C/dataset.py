"""Dataset for R4-C reaction-guided contrastive learning."""

from __future__ import annotations

import json
from pathlib import Path

from torch.utils.data import Dataset


class ReactionPairDataset(Dataset):
    """One mined (anchor response, positive response) pair per item."""

    def __init__(self, pair_path: str | Path) -> None:
        self.pair_path = Path(pair_path)
        self.pairs: list[dict] = []

        with self.pair_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)

                anchor = row.get("anchor_response", "").strip()
                positive = row.get("positive_response", "").strip()

                if not anchor or not positive:
                    continue

                self.pairs.append(row)

        if not self.pairs:
            raise ValueError(f"No valid pairs found in {self.pair_path}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[str, str]:
        row = self.pairs[index]
        return row["anchor_response"], row["positive_response"]

    def summary(self) -> dict:
        anchors = {row["anchor_idx"] for row in self.pairs}
        similarities = [row["reaction_similarity"] for row in self.pairs]

        return {
            "pairs": len(self.pairs),
            "unique_anchors": len(anchors),
            "mean_reaction_similarity": sum(similarities) / len(similarities),
            "min_reaction_similarity": min(similarities),
            "max_reaction_similarity": max(similarities),
        }

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Iterator

from torch.utils.data import Sampler

from .dataset import R3ContrastiveDataset


class R3BalancedBatchSampler(Sampler[list[int]]):
    """
    Strategy-aware batch sampler for the R3 supervised contrastive experiment.

    The dataset itself stores only:
        text + strategy label

    This sampler controls *batch composition* so that every selected strategy
    contributes multiple samples to a batch. Positive/negative relationships
    are still NOT created here. They are inferred later inside the SupCon loss:

        same label      -> positive
        different label -> negative

    Default R3 setting:
        all 8 ESConv strategies x 4 samples = batch size 32

    Sampling behavior
    -----------------
    - Samples are shuffled within each strategy pool.
    - When a strategy pool runs out, it is reshuffled and reused.
      Therefore minority classes can be oversampled.
    - By default, the number of batches is approximately one ordinary pass
      through the dataset: ceil(len(dataset) / batch_size).
    - Call set_epoch(epoch) before each epoch if deterministic-but-different
      shuffling across epochs is desired.
    """

    def __init__(
        self,
        dataset: R3ContrastiveDataset,
        samples_per_strategy: int = 4,
        strategies_per_batch: int | None = None,
        num_batches: int | None = None,
        seed: int = 42,
    ) -> None:
        if samples_per_strategy < 2:
            raise ValueError(
                "samples_per_strategy must be >= 2 for SupCon so that each "
                "anchor has at least one positive sample in the batch."
            )

        self.dataset = dataset
        self.samples_per_strategy = samples_per_strategy
        self.seed = seed
        self.epoch = 0

        self.label_to_indices = self._build_label_index()
        self.labels = sorted(self.label_to_indices)

        if len(self.labels) < 2:
            raise ValueError(
                "R3 SupCon needs at least two strategy classes so that "
                "negative samples exist in each full-class batch."
            )

        if strategies_per_batch is None:
            strategies_per_batch = len(self.labels)

        if not 2 <= strategies_per_batch <= len(self.labels):
            raise ValueError(
                "strategies_per_batch must be between 2 and the number of "
                f"available strategies ({len(self.labels)}). Got "
                f"{strategies_per_batch}."
            )

        self.strategies_per_batch = strategies_per_batch
        self.batch_size = (
            self.strategies_per_batch * self.samples_per_strategy
        )

        if num_batches is None:
            num_batches = math.ceil(len(self.dataset) / self.batch_size)

        if num_batches <= 0:
            raise ValueError("num_batches must be a positive integer.")

        self.num_batches = num_batches

    def _build_label_index(self) -> dict[int, list[int]]:
        label_to_indices: dict[int, list[int]] = defaultdict(list)

        # One-time O(N) indexing. We do not generate pair combinations.
        for index in range(len(self.dataset)):
            label = int(self.dataset[index]["label"])
            label_to_indices[label].append(index)

        empty_labels = [
            label
            for label in self.dataset.id_to_strategy
            if not label_to_indices.get(label)
        ]

        if empty_labels:
            raise ValueError(
                "Found strategy labels with no dataset samples: "
                f"{empty_labels}"
            )

        return dict(label_to_indices)

    def set_epoch(self, epoch: int) -> None:
        """
        Change the deterministic shuffle stream between epochs.

        Example:
            for epoch in range(num_epochs):
                sampler.set_epoch(epoch)
                for batch in loader:
                    ...
        """
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)

        pools = {
            label: list(indices)
            for label, indices in self.label_to_indices.items()
        }
        positions = {label: 0 for label in self.labels}

        for pool in pools.values():
            rng.shuffle(pool)

        for _ in range(self.num_batches):
            if self.strategies_per_batch == len(self.labels):
                selected_labels = list(self.labels)
            else:
                selected_labels = rng.sample(
                    self.labels,
                    self.strategies_per_batch,
                )

            batch_indices: list[int] = []

            for label in selected_labels:
                chosen, new_position = self._take_from_pool(
                    label=label,
                    pool=pools[label],
                    position=positions[label],
                    count=self.samples_per_strategy,
                    rng=rng,
                )

                positions[label] = new_position
                batch_indices.extend(chosen)

            # Avoid fixed strategy blocks inside a batch.
            rng.shuffle(batch_indices)
            yield batch_indices

    @staticmethod
    def _take_from_pool(
        label: int,
        pool: list[int],
        position: int,
        count: int,
        rng: random.Random,
    ) -> tuple[list[int], int]:
        """
        Draw `count` samples from one strategy pool.

        If the pool reaches the end, reshuffle and continue from the start.
        This gives balanced batches without materializing positive/negative
        pairs and naturally oversamples smaller strategy classes when needed.
        """
        if not pool:
            raise ValueError(f"Strategy label {label} has an empty pool.")

        chosen: list[int] = []

        while len(chosen) < count:
            remaining = len(pool) - position
            needed = count - len(chosen)

            if remaining >= needed:
                chosen.extend(pool[position : position + needed])
                position += needed
            else:
                if remaining > 0:
                    chosen.extend(pool[position:])

                rng.shuffle(pool)
                position = 0

            if position == len(pool):
                rng.shuffle(pool)
                position = 0

        return chosen, position

    def batch_label_counts(self, batch_indices: list[int]) -> Counter:
        """Return strategy-label counts for debugging one sampled batch."""
        return Counter(
            int(self.dataset[index]["label"])
            for index in batch_indices
        )

    def batch_strategy_counts(self, batch_indices: list[int]) -> dict[str, int]:
        """Human-readable strategy counts for debugging one sampled batch."""
        label_counts = self.batch_label_counts(batch_indices)

        return {
            self.dataset.id_to_strategy[label]: count
            for label, count in sorted(label_counts.items())
        }

    def summary(self) -> dict:
        return {
            "dataset_split": self.dataset.split,
            "num_samples": len(self.dataset),
            "num_strategies": len(self.labels),
            "strategies_per_batch": self.strategies_per_batch,
            "samples_per_strategy": self.samples_per_strategy,
            "batch_size": self.batch_size,
            "num_batches": self.num_batches,
            "dataset_label_counts": {
                self.dataset.id_to_strategy[label]: len(indices)
                for label, indices in sorted(self.label_to_indices.items())
            },
        }


def sanity_check_sampler(
    sampler: R3BalancedBatchSampler,
    num_batches_to_check: int = 3,
) -> None:
    print("\n===== R3 SAMPLER CHECK =====")
    print(sampler.summary())

    iterator = iter(sampler)

    for batch_no in range(min(num_batches_to_check, len(sampler))):
        batch_indices = next(iterator)
        counts = sampler.batch_strategy_counts(batch_indices)

        assert len(batch_indices) == sampler.batch_size
        assert len(counts) == sampler.strategies_per_batch
        assert all(
            count == sampler.samples_per_strategy
            for count in counts.values()
        )

        print(f"batch {batch_no}: {counts}")

    print("sampler sanity check passed")


if __name__ == "__main__":
    import argparse

    from .dataset import build_r3_datasets

    parser = argparse.ArgumentParser()
    parser.add_argument("jsonl_path", type=str)
    parser.add_argument("--samples-per-strategy", type=int, default=4)
    parser.add_argument("--strategies-per-batch", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_ds, _, _ = build_r3_datasets(args.jsonl_path)

    sampler = R3BalancedBatchSampler(
        dataset=train_ds,
        samples_per_strategy=args.samples_per_strategy,
        strategies_per_batch=args.strategies_per_batch,
        seed=args.seed,
    )

    sanity_check_sampler(sampler)

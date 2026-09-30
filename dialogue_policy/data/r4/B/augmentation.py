from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

VALID_SPLITS = {
    "train",
    "val",
}

VALID_AUGMENTATION_TYPES = {
    "paraphrase",
}


@dataclass
class AugmentedPair:
    dataset: str
    conv_id: str
    turn_id: int
    split: str

    original_response: str
    augmented_response: str

    augmentation_type: str = "paraphrase"

    def validate(self) -> None:

        if not self.dataset:
            raise ValueError(
                "dataset must not be empty"
            )

        if not self.conv_id:
            raise ValueError(
                "conv_id must not be empty."
            )

        if self.split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split: {self.split}. "
                f"Expected one of {VALID_SPLITS}"
            )

        if not self.original_response.strip():
            raise ValueError(
                "original_response must not be empty."
            )

        if not self.augmented_response.strip():
            raise ValueError(
                "augmented_response must not be empty."
            )

        if (self.augmentation_type not in VALID_AUGMENTATION_TYPES):
            raise ValueError(
                "Invalid augmentation_type: "
                f"{self.augmentation_type}"
            )

        if (self.original_response.strip() == self.augmented_response.strip()):
            raise ValueError(
                "original_response and augmented_response "
                "must not be identical."
            )

    def to_dict(self) -> dict:
        self.validate()
        return asdict(self)


def save_augmented_pairs(
    pairs: Iterable[AugmentedPair],
    output_path: str | Path,
) -> None:
    
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    count = 0

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for pair in pairs:

            data = pair.to_dict()

            f.write(
                json.dumps(
                    data,
                    ensure_ascii=False,
                )
                + "\n"
            )

            count += 1

    print(
        f"Saved {count} augmented pairs "
        f"to {output_path}"
    )


def load_augmented_pairs(
    path: str | Path,
) -> list[AugmentedPair]:

    path = Path(path)

    if not path.exists():
        raise ValueError(
            f"Augmentation file not found: {path}"
        )

    pairs = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line_number, line in enumerate(
            f,
            start=1
        ):

            if not line.strip():
                continue

            data = json.loads(line)

            try:
                pair = AugmentedPair(**data)
                pair.validate()

            except Exception as e:
                raise ValueError(
                    "Invalid augmentation sample at "
                    f"line={line_number}: {e}"
                ) from e

            pairs.append(pair)

    return pairs
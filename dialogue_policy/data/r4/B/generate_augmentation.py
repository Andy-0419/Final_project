from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from dialogue_policy.data.r4.B.augmentation import (AugmentedPair, save_augmented_pairs)

MODEL_NAME = "Vamsi/T5_Paraphrase_Paws"

JSONL_PATH = Path(
    "dialogue_policy/data/processed/esconv_interactions.jsonl"
)

OUTPUT_DIR = Path(
    "/content/drive/MyDrive/Final_project/"
    "dialogue_policy/data/r4/B"
)

SPLITS = (
    "train",
    "val",
)

MAX_INPUT_LENGTH = 256
MAX_OUTPUT_LENGTH = 256

BATCH_SIZE = 16

SEED = 42

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_responses(
    jsonl_path: Path,
    split: str,
):
    samples = []

    with jsonl_path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1,
        ):

            if not line.strip():
                continue

            sample = json.loads(line)

            if sample.get("split") != split:
                continue

            response = str(
                sample.get(
                    "agent_response",
                    "",
                )
            ).strip()

            if not response:
                raise ValueError(
                    "Empty agent_response at "
                    f"line={line_number}"
                )

            samples.append({
                "dataset": sample.get(
                    "dataset",
                    "ESConv",
                ),
                "conv_id": sample.get(
                    "conv_id"
                ),
                "turn_id": sample.get(
                    "turn_id"
                ),
                "split": split,
                "response": response,
            })

    return samples

class T5Paraphraser:

    def __init__(
        self,
        model_name: str,
        device: torch.device,
    ):

        self.device = device

        print(
            f"Loading paraphraser: {model_name}"
        )

        self.tokenizer = (AutoTokenizer.from_pretrained(model_name))

        self.model = (AutoModelForSeq2SeqLM.from_pretrained(model_name))

        self.model.to(device)
        self.model.eval()

    @torch.no_grad()
    def paraphrase_batch(
        self,
        sentences: list[str],
    ) -> list[str]:

        texts = [
            "paraphrase: " + sentence + " </s>"
            for sentence in sentences
        ]

        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_LENGTH,
        )

        encoded = {
            k: v.to(self.device)
            for k, v in encoded.items()
        }

        outputs = self.model.generate(
            **encoded,
            max_length=MAX_OUTPUT_LENGTH,
            do_sample=True,
            top_k=120,
            top_p=0.95,
            num_return_sequences=1,
        )

        paraphrases = self.tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        return [
            text.strip()
            for text in paraphrases
        ]



def generate_split(
    paraphraser: T5Paraphraser,
    split: str,
):

    samples = load_responses(
        JSONL_PATH,
        split
    )

    print()
    print(
        f"===== GENERATING {split.upper()} ====="
    )

    print(
        "samples:",
        len(samples),
    )

    pairs = []

    skipped_identical = 0
    failed = 0

    for start_idx in tqdm(
        range(0, len(samples), BATCH_SIZE),
        desc=f"Paraphrasing {split}",
    ):

        batch_samples = samples[
            start_idx:start_idx + BATCH_SIZE
        ]

        originals = [
            sample["response"]
            for sample in batch_samples
        ]

        try:
            augmented_batch = (
                paraphraser.paraphrase_batch(
                    originals
                )
            )

        except Exception as e:

            print()
            print(
                f"Batch generation failed "
                f"at index={start_idx}: {e}"
            )

            failed += len(batch_samples)
            continue

        # 혹시 generation 결과 개수가 맞지 않는 경우 방어
        if len(augmented_batch) != len(batch_samples):

            print()
            print(
                f"Batch size mismatch at "
                f"index={start_idx}: "
                f"expected={len(batch_samples)}, "
                f"got={len(augmented_batch)}"
            )

            failed += len(batch_samples)
            continue

        for sample, original, augmented in zip(
            batch_samples,
            originals,
            augmented_batch,
        ):

            if not augmented:
                failed += 1
                continue

            if (
                original.strip().lower()
                == augmented.strip().lower()
            ):
                skipped_identical += 1
                continue

            pair = AugmentedPair(
                dataset=sample["dataset"],
                conv_id=sample["conv_id"],
                turn_id=sample["turn_id"],
                split=sample["split"],
                original_response=original,
                augmented_response=augmented,
                augmentation_type="paraphrase",
            )

            pairs.append(pair)

    print()
    print(
        "generated         :",
        len(pairs),
    )
    print(
        "identical skipped :",
        skipped_identical,
    )
    print(
        "failed            :",
        failed,
    )

    output_path = (
        OUTPUT_DIR
        / f"{split}_pairs.jsonl"
    )

    save_augmented_pairs(
        pairs,
        output_path,
    )


def main():
    set_seed(SEED)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "===== R4-B AUGMENTATION ====="
    )
    print(
        "device:",
        device,
    )
    print(
        "model :",
        MODEL_NAME,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    paraphraser = T5Paraphraser(
        model_name=MODEL_NAME,
        device=device,
    )

    for split in SPLITS:

        generate_split(
            paraphraser=paraphraser,
            split=split
        )




if __name__ == "__main__":
    main()
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from dialogue_policy.data.r4.model import R4Encoder

JSONL_PATH = Path(
    "dialogue_policy/data/processed/esconv_interactions.jsonl"
)

CHECKPOINT_PATH = Path(
    "dialogue_policy/data/r4/C/checkpoints/r4_c_best.pt"
)

OUTPUT_DIR = Path(
    "dialogue_policy/data/embeddings"
)

BATCH_SIZE = 64
MAX_LENGTH = 256

SPLITS = (
    "train",
    #"val",
    #"test",
)


class R4RepresentationDataset(Dataset):

    def __init__(
        self,
        jsonl_path: str | Path,
        split: str,
    ):
        self.jsonl_path = Path(jsonl_path)
        self.split = split

        if not self.jsonl_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.jsonl_path}"
            )

        self.responses = self._load_responses()

        if not self.responses:
            raise ValueError(
                f"No samples found for split='{split}'"
            )

    def _load_responses(self):

        responses = []

        with self.jsonl_path.open(
            "r",
            encoding="utf-8",
        ) as f:

            for line_number, line in enumerate(
                f,
                start=1,
            ):

                if not line.strip():
                    continue

                sample = json.loads(line)

                if sample.get("split") != self.split:
                    continue

                response = str(
                    sample.get(
                        "agent_response",
                        "",
                    )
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


def load_model(
    checkpoint_path: str | Path,
    device: torch.device,
):

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    config = checkpoint.get(
        "config",
        {}
    )

    model = R4Encoder(
        model_name=config.get(
            "model_name",
            "sentence-transformers/all-MiniLM-L6-v2"
        ),
        projection_dim=config.get(
            "projection_dim",
            128,
        ),
        projection_dropout=config.get(
            "projection_dropout",
            0.0,
        ),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)

    # Dropout OFF for deterministic extraction.
    model.eval()

    print(
        "checkpoint epoch   :",
        checkpoint.get("epoch"),
    )

    print(
        "checkpoint val_loss:",
        checkpoint.get("val_loss"),
    )

    print(
        "experiment         :",
        config.get("experiment"),
    )

    return model, config


@torch.no_grad()
def extract_representations(
    model,
    tokenizer,
    loader,
    device,
):
    model.eval()

    h_batches = []
    z_batches = []

    for responses in tqdm(
        loader,
        desc="Extracting"
    ):

        tokens = tokenizer(
            list(responses),
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        tokens = {
            key: value.to(device)
            for key, value in tokens.items()
            if key in {
                "input_ids",
                "attention_mask",
                "token_type_ids",
            }
        }

        h, z = model(**tokens)

        h_batches.append(h.cpu().numpy())

        z_batches.append(z.cpu().numpy())

    h_embeddings = np.concatenate(
        h_batches,
        axis=0
    )

    z_embeddings = np.concatenate(
        z_batches,
        axis=0
    )

    return (h_embeddings, z_embeddings)


def extract_split(
    model,
    tokenizer,
    split,
    device,
):

    dataset = R4RepresentationDataset(
        jsonl_path=JSONL_PATH,
        split=split,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
    )

    print()
    print(
        f"===== split: {split} ====="
    )

    print(
        "samples:",
        len(dataset),
    )

    h, z = extract_representations(
        model=model,
        tokenizer=tokenizer,
        loader=loader,
        device=device,
    )

    print(
        "h shape:",
        h.shape,
    )

    print(
        "z shape:",
        z.shape,
    )

    return h, z

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "===== R4-C REPRESENTATION EXTRACTION ====="
    )

    print("device     :", device)
    print("jsonl      :", JSONL_PATH)
    print("checkpoint :", CHECKPOINT_PATH)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model, config = load_model(
        checkpoint_path=CHECKPOINT_PATH,
        device=device,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.get(
            "model_name",
            "sentence-transformers/all-MiniLM-L6-v2",
        )
    )

    for split in SPLITS:

        h, z = extract_split(
            model=model,
            tokenizer=tokenizer,
            split=split,
            device=device,
        )

        h_path = (
            OUTPUT_DIR
            / f"r4_c_{split}_h.npy"
        )

        z_path = (
            OUTPUT_DIR
            / f"r4_c_{split}_z.npy"
        )

        np.save(
            h_path,
            h,
        )

        np.save(
            z_path,
            z,
        )

        print(
            "saved:",
            h_path,
        )

        print(
            "saved:",
            z_path,
        )

    print()
    print(
        "===== EXTRACTION FINISHED ====="
    )


if __name__ == "__main__":
    main()
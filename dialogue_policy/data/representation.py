"""
representation.py
    ├─ response_only()
    ├─ joint_context_response()
    └─ separate_context_response()
"""

import json
import numpy as np

from dialogue_policy.data.text_encoder import TextEncoder

class DialogueRepresentation:
    def __init__(self, encoder: TextEncoder | None = None):
        self.encoder = encoder or TextEncoder()

    def response_only(
        self,
        jsonl_path: str,
        split: str = "train",
        batch_size: int = 64
    ) -> np.array:

        responses = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)

                if sample["split"] != split:
                    continue

                responses.append(sample["agent_response"])

        if not responses:
            raise ValueError(f"No samlples fount for split {split}")

        print(f"[Representation] split={split}")
        print(f"[Representation] responses={len(responses)}")

        embeddings = self.encoder.model.encode(
            responses,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return embeddings.astype(np.float32)

    def joint_context_response(
        self,
        jsonl_path: str,
        split: str = "train",
        batch_size: int = 64,
    ) -> np.ndarray:

        joint_texts = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)

                if sample["split"] != split:
                    continue

                context = sample["context"]
                response = sample["agent_response"]

                context_lines = []

                for turn in context:
                    role = turn["role"]
                    text = turn["text"]

                    if role == "user":
                        speaker = "USER"
                    elif role == "agent":
                        speaker = "AGENT"
                    else:
                        speaker = role.upper()

                    context_lines.append(
                        f"{speaker}: {text}"
                    )

                context_text = "\n".join(context_lines)

                joint_text = (
                    f"{context_text}\n"
                    f"[RESPONSE]\n"
                    f"AGENT: {response}"
                )

                joint_texts.append(joint_text)

        if not joint_texts:
            raise ValueError(
                f"No samples found for split='{split}'"
            )

        print(f"[Representataion] split={split}")
        print(f"[Representataion] joint samples={len(joint_texts)}")

        embeddings = self.encoder.model.encode(
            joint_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return embeddings.astype(np.float32)

    def separate_context_response(
        self,
        jsonl_path: str,
        split: str = "train",
        batch_size: int = 64,
    ) -> np.ndarray:

        context_texts = []
        responses = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)

                if sample["split"] != split:
                    continue

                context = sample["context"]
                response = sample["agent_response"]

                context_lines = []

                for turn in context:
                    role = turn["role"]
                    text = turn["text"]

                    if role == "user":
                        speaker = "USER"
                    elif role == "agent":
                        speaker = "AGENT"
                    else:
                        speaker = role.upper()

                    context_lines.append(
                        f"{speaker}: {text}"
                    )

                context_text = "\n".join(context_lines)

                context_texts.append(context_text)
                responses.append(response)

        if not context_texts:
            raise ValueError(
                f"No samples found for split='{split}'"
            )

        assert len(context_texts) == len(responses)

        print(f"[Representation] split={split}")
        print(
            f"[Representation] separate samples="
            f"{len(context_texts)}"
        )

        context_embeddings = self.encoder.model.encode(
            context_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        response_embeddings = self.encoder.model.encode(
            responses,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        embeddings = np.concatenate(
            [
                context_embeddings,
                response_embeddings,
            ],
            axis=1,
        )

        return embeddings

    def delta_context_response(
        self,
        jsonl_path: str,
        split: str = "train",
        batch_size: int = 64
    ) -> np.ndarray:

        context_texts = []
        responses = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                sample = json.loads(line)

                if sample["split"] != split:
                    continue

                context = sample["context"]
                response = sample["agent_response"]

                context_lines = []

                for turn in context:
                    role = turn["role"]
                    text = turn["text"]

                    if role == "user":
                        speaker = "USER"
                    elif role == "agent":
                        speaker = "AGENT"
                    else:
                        speaker = role.upper()

                    context_lines.append(
                        f"{speaker}: {text}"
                    )

                context_text = "\n".join(context_lines)

                context_texts.append(context_text)
                responses.append(response)

        if not context_texts:
            raise ValueError(
                f"No samples found for split='{split}'"
            )

        assert len(context_texts) == len(responses)

        print(f"[Representation] split={split}")
        print(
            f"[Representation] delta samples="
            f"{len(context_texts)}"
        )

        context_embeddings = self.encoder.model.encode(
            context_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        response_embeddings = self.encoder.model.encode(
            responses,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        # Context -> Response direction
        delta_embeddings = (
            response_embeddings - context_embeddings
        )

        # L2 normalization
        norms = np.linalg.norm(
            delta_embeddings,
            axis=1,
            keepdims=True,
        )

        delta_embeddings = (
            delta_embeddings
            / np.clip(norms, 1e-12, None)
        )

        print(
            "[Representation] delta shape=",
            delta_embeddings.shape,
        )

        return delta_embeddings.astype(np.float32)
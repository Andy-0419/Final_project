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
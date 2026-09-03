from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Iterable

@dataclass
class InteractionSample:
    dataset: str
    conv_id: str
    turn_id: int
    context: list[dict[str, str]]
    user_utterance: str
    agent_response: str
    next_user_utterance: str
    strategy: str | None = None
    feedback: float | None = None
    split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean_text(text: str | None) -> str:
    if text is None:
        return ""
    return " ".join(str(text).strip().split())

def _parse_feedback(annotation: dict[str, Any] | None) -> float | None:
    if not annotation:
        return None

    value = annotation.get("feedback")
    if value in (None, ""):
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None

# start index ~ end_index 사이 턴들을 통해 맥락 생성. end_idx 는 반드시 supporter 직전 seeker turn 을 포인팅 해야 함.
def _build_context(                                 
    dialogue: list[dict[str, Any]],
    end_idx: int,
    max_context_turns: int | None
) -> list[dict[str, Any]]:
    
    start_idx = 0 if max_context_turns is None else max(0, end_idx - max_context_turns + 1)

    context: list[dict[str, str]] = []
    for turn in dialogue[start_idx : end_idx + 1]:
        speaker = turn.get("speaker")
        if speaker not in {"seeker", "supporter"}:
            continue

        text = _clean_text(turn.get("content"))
        if not text:
            continue

        context.append({
            "role": "user" if speaker == "seeker" else "agent",
            "text": text,
        })

    return context

# Load ESConv as Context_t -> Response_t -> User_(t+1) samples
# strict_triplet = True 를 통해 명확히 seeker - supporter - seeker 의 순서를 유지하도록 하여 추후 데이터 누수 현상을 방지.
def load_esconv_interactions(           
    json_path: str | Path,
    max_context_turns: int | None = 6,
    strict_triplet: bool = True,
) -> list[InteractionSample]:
    json_path = Path(json_path)

    with json_path.open("r", encoding="utf-8") as f:
        conversations = json.load(f)

    samples: list[InteractionSample] = []

    for conv_idx, conv in enumerate(conversations):
        dialog = conv.get("dialog", [])
        conv_id = str(conv.get("conv_id", conv.get("id", f"esconv_{conv_idx}")))

        conv_metadata = {
            "experience_type": conv.get("experience_type"),
            "emotion_type": conv.get("emotion_type"),
            "problem_type": conv.get("problem_type"),
            "situation": conv.get("situation"),
            "survey_score": conv.get("survey_score"),
        }

        #i 는 supporter response / action turn
        for i in range(1, len(dialog) - 1):
            current = dialog[i]
            if current.get("speaker") != "supporter":
                continue

            prev_turn = dialog[i - 1]
            next_turn = dialog[i + 1]

            if strict_triplet:
                if prev_turn.get("speaker") != "seeker":
                    continue
                if next_turn.get("speaker") != "seeker":
                    continue

            else:       # 이 경우는 추후 멀티 데이터셋을 통한 실험에서 사용하기 위함. 기본 사항은 항상 True 모드로 설정
                if prev_turn.get("speaker") == "supporter" or next_turn.get("speaker") == "supporter":
                    continue

            user_utterance = _clean_text(prev_turn.get("content"))
            agent_response = _clean_text(current.get("content"))
            next_user_utterance = _clean_text(next_turn.get("content"))

            if not user_utterance or not agent_response or not next_user_utterance:
                continue

            annotation = current.get("annotation") or {}
            strategy = annotation.get("strategy")
            feedback = _parse_feedback(next_turn.get("annotation"))

            context = _build_context(
                dialogue=dialog,
                end_idx=i - 1,
                max_context_turns=max_context_turns,
            )

            samples.append(
                InteractionSample(
                    dataset="esconv",
                    conv_id=conv_id,
                    turn_id=i,
                    context=context,
                    user_utterance=user_utterance,
                    agent_response=agent_response,
                    next_user_utterance=next_user_utterance,
                    strategy=strategy,
                    feedback=feedback,
                    metadata=conv_metadata,
                )
            )

    return samples

def assign_conversation_splits(
    samples: list[InteractionSample],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42
) -> list[InteractionSample]:
    if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Expected train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1")

    conv_ids = sorted({sample.conv_id for sample in samples})
    rng = random.Random(seed)
    rng.shuffle(conv_ids)

    n = len(conv_ids)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    split_map = {cid: "train" for cid in conv_ids[:train_end]}
    split_map.update({cid: "val" for cid in conv_ids[train_end:val_end]})
    split_map.update({cid: "test" for cid in conv_ids[val_end:]})

    for sample in samples:
        sample.split = split_map[sample.conv_id]

    return samples

def save_jsonl(samples: Iterable[InteractionSample], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")


def summarize_samples(samples: list[InteractionSample]) -> dict[str, Any]:
    from collections import Counter

    split_counts = Counter(sample.split for sample in samples)
    strategy_counts = Counter(sample.strategy for sample in samples)
    conv_ids = {sample.conv_id for sample in samples}

    context_lengths = [len(sample.context) for sample in samples]

    return {
        "num_conversations": len(conv_ids),
        "num_interactions": len(samples),
        "split_counts": dict(split_counts),
        "strategy_counts": dict(strategy_counts),
        "avg_context_turns": (
            sum(context_lengths) / len(context_lengths) if context_lengths else 0.0
        ),
        "missing_strategy": sum(sample.strategy is None for sample in samples),
        "feedback_available": sum(sample.feedback is not None for sample in samples),
    }

###=========================================================================================================== sanity check block
def check_missing_conversations(
    json_path: str | Path,
    samples: list[InteractionSample]
):
    json_path = Path(json_path)

    with json_path.open("r", encoding="utf-8") as f:
        conversations = json.load(f)

    raw_conv_ids = set()

    for conv_idx, conv in enumerate(conversations):
        conv_id = str(
            conv.get(
                "conv_id",
                conv.get("id", f"esconv_{conv_idx}")
            )
        )

        raw_conv_ids.add(conv_id)

    used_conv_ids = {
        sample.conv_id
        for sample in samples
    }

    missing_conv_ids = raw_conv_ids - used_conv_ids

    print("\n===== CONVERSATION CHECK =====")
    print("raw conversations :", len(raw_conv_ids))
    print("used conversations:", len(used_conv_ids))
    print("missing           :", len(missing_conv_ids))
    print("missing ids       :", sorted(missing_conv_ids))

    return missing_conv_ids

def inspect_conversations(
    json_path: str | Path,
    target_conv_ids: set[str]
):
    with Path(json_path).open("r", encoding="utf-8") as f:
        conversations = json.load(f)

    for conv_idx, conv in enumerate(conversations):

        conv_id = str(
            conv.get(
                "conv_id",
                conv.get("id", f"esconv_{conv_idx}")
            )
        )

        if conv_id not in target_conv_ids:
            continue

        print(f"\n===== {conv_id} =====")

        for i, turn in enumerate(conv.get("dialog", [])):
            print(
                i,
                turn.get("speaker"),
                ":",
                _clean_text(turn.get("content"))
            )

def summarize_samples(
    samples: list[InteractionSample]
) -> dict[str, Any]:

    from collections import Counter, defaultdict

    split_interaction_counts = Counter(
        sample.split for sample in samples
    )

    split_conv_ids = defaultdict(set)

    for sample in samples:
        split_conv_ids[sample.split].add(
            sample.conv_id
        )

    split_conversation_counts = {
        split: len(conv_ids)
        for split, conv_ids
        in split_conv_ids.items()
    }

    strategy_counts = Counter(
        sample.strategy for sample in samples
    )

    conv_ids = {
        sample.conv_id
        for sample in samples
    }

    context_lengths = [
        len(sample.context)
        for sample in samples
    ]

    return {
        "num_conversations": len(conv_ids),
        "num_interactions": len(samples),

        "split_interaction_counts":
            dict(split_interaction_counts),

        "split_conversation_counts":
            split_conversation_counts,

        "strategy_counts":
            dict(strategy_counts),

        "avg_context_turns": (
            sum(context_lengths) / len(context_lengths)
            if context_lengths else 0.0
        ),

        "missing_strategy":
            sum(
                sample.strategy is None
                for sample in samples
            ),

        "feedback_available":
            sum(
                sample.feedback is not None
                for sample in samples
            ),
    }

def check_split_ratios(
    samples: list[InteractionSample]
):
    split_to_conv = {}

    for split in ["train", "val", "test"]:

        split_to_conv[split] = {
            s.conv_id
            for s in samples
            if s.split == split
        }

    total = sum(
        len(ids)
        for ids in split_to_conv.values()
    )

    print("\n===== SPLIT RATIO CHECK =====")

    for split, ids in split_to_conv.items():

        ratio = len(ids) / total

        print(
            f"{split:5s}: "
            f"{len(ids):4d} conversations "
            f"({ratio:.3%})"
        )


def analyze_esconv_exclusions(
    json_path: str | Path
):
    with Path(json_path).open(
        "r",
        encoding="utf-8"
    ) as f:
        conversations = json.load(f)

    stats = {
        "total_conversations": len(conversations),

        "total_turns": 0,
        "supporter_turns": 0,

        "valid_triplets": 0,

        "no_prev_turn": 0,
        "no_next_turn": 0,

        "prev_not_seeker": 0,
        "next_not_seeker": 0,

        "empty_user": 0,
        "empty_response": 0,
        "empty_next_user": 0,
    }

    for conv in conversations:

        dialog = conv.get("dialog", [])

        stats["total_turns"] += len(dialog)

        for i, turn in enumerate(dialog):

            if turn.get("speaker") != "supporter":
                continue

            stats["supporter_turns"] += 1

            if i == 0:
                stats["no_prev_turn"] += 1
                continue

            if i == len(dialog) - 1:
                stats["no_next_turn"] += 1
                continue

            prev_turn = dialog[i - 1]
            next_turn = dialog[i + 1]

            if prev_turn.get("speaker") != "seeker":
                stats["prev_not_seeker"] += 1
                continue

            if next_turn.get("speaker") != "seeker":
                stats["next_not_seeker"] += 1
                continue

            user = _clean_text(
                prev_turn.get("content")
            )

            response = _clean_text(
                turn.get("content")
            )

            next_user = _clean_text(
                next_turn.get("content")
            )

            if not user:
                stats["empty_user"] += 1
                continue

            if not response:
                stats["empty_response"] += 1
                continue

            if not next_user:
                stats["empty_next_user"] += 1
                continue

            stats["valid_triplets"] += 1

    print("\n===== ESConv EXCLUSION CHECK =====")

    for key, value in stats.items():
        print(f"{key:22s}: {value}")

    return stats

def check_metadata(
    samples: list[InteractionSample]
):

    fields = [
        "experience_type",
        "emotion_type",
        "problem_type",
        "situation",
        "survey_score",
    ]

    print("\n===== METADATA CHECK =====")

    for field_name in fields:

        missing = sum(
            sample.metadata.get(field_name)
            in (None, "", [])
            for sample in samples
        )

        print(
            f"{field_name:18s}: "
            f"missing {missing}/{len(samples)} "
            f"({missing / len(samples):.2%})"
        )

def check_metadata_consistency(
    samples: list[InteractionSample]
):
    from collections import defaultdict

    conv_metadata = defaultdict(list)

    for sample in samples:
        conv_metadata[sample.conv_id].append(
            sample.metadata
        )

    inconsistent = []

    for conv_id, metadata_list \
            in conv_metadata.items():

        first = metadata_list[0]

        if any(
            metadata != first
            for metadata in metadata_list[1:]
        ):
            inconsistent.append(conv_id)

    print("\n===== METADATA CONSISTENCY =====")
    print(
        "inconsistent conversations:",
        len(inconsistent)
    )

    assert len(inconsistent) == 0

    print("metadata consistency passed")

def check_feedback(
    samples: list[InteractionSample]
):
    from collections import Counter

    values = [
        sample.feedback
        for sample in samples
        if sample.feedback is not None
    ]

    print("\n===== FEEDBACK CHECK =====")
    print("available:", len(values))
    print("unique:", sorted(set(values)))
    print("distribution:", Counter(values))

    if values:
        print("min:", min(values))
        print("max:", max(values))

def basic_sanity_check(dataset):
    assert len(dataset) > 0

    for sample in dataset:

        assert sample.dataset == "esconv"

        assert sample.user_utterance
        assert sample.agent_response
        assert sample.next_user_utterance

        assert len(sample.context) > 0

        assert (
            sample.context[-1]["text"]
            == sample.user_utterance
        )

        assert (
            sample.context[-1]["role"]
            == "user"
        )

    print("basic sanity check passed")

def conversation_split_check(dataset):
    train_ids = {
        s.conv_id
        for s in dataset
        if s.split == "train"
    }

    val_ids = {
        s.conv_id
        for s in dataset
        if s.split == "val"
    }

    test_ids = {
        s.conv_id
        for s in dataset
        if s.split == "test"
    }

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    print("conversation split check passed")


###================================================================================================================================

if __name__ == "__main__":
    import argparse
    from pprint import pprint

    parser = argparse.ArgumentParser()
    parser.add_argument("esconv_json", type=str)
    parser.add_argument("output_jsonl", type=str)
    parser.add_argument("--context-turns", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = load_esconv_interactions(
        json_path=args.esconv_json,
        max_context_turns=args.context_turns,
        strict_triplet=True
    )

    assign_conversation_splits(samples=dataset, seed=args.seed)

    # 기존 sanity check
    basic_sanity_check(dataset)
    conversation_split_check(dataset)

    # Dataset V2 final checks
    missing_ids = check_missing_conversations(
        args.esconv_json,
        dataset
    )

    inspect_conversations(
        args.esconv_json,
        missing_ids
    )

    stats = analyze_esconv_exclusions(
        args.esconv_json
    )

    assert stats["valid_triplets"] == len(dataset)

    check_split_ratios(dataset)
    check_metadata(dataset)
    check_metadata_consistency(dataset)
    check_feedback(dataset)

    save_jsonl(
        dataset,
        args.output_jsonl
    )

    pprint(
        summarize_samples(dataset)
    )
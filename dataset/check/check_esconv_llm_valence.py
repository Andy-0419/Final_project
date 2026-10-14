"""LLM-based qualitative valence audit for 100 ESConv train interaction triples.

Run from project root:
  pip install -U openai
  python -m dataset.check.check_esconv_llm_valence

Requires OPENAI_API_KEY in environment. No local MiniLM checkpoint required.
The LLM labels are reference annotations, NOT human ground truth.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

from openai import OpenAI

LABELS = {"negative", "neutral", "positive"}

SYSTEM_PROMPT = """You are an expert annotator for a research audit of emotional reactions in English supportive conversations.
You receive independent triples: current_user, agent_response, next_user.
Classify the emotional VALENCE expressed by next_user IN RESPONSE to the agent_response, using the other two turns for context.
Use exactly one label: negative, neutral, positive.
- negative: explicitly expresses distress, frustration, anger, sadness, fear, dissatisfaction or other negative feeling.
- positive: expresses relief, gratitude, hope, happiness, encouragement, satisfaction or other positive feeling.
- neutral: primarily factual, clarifying, acknowledging, or emotionally indeterminate; mentioning a negative topic alone does NOT automatically mean negative.
If mixed, choose the dominant emotion expressed in next_user, not the general conversation topic. Do not infer an emotion absent from the text.
Also translate ALL THREE utterances into natural Korean faithfully; preserve hedging and emotional nuance, do not add information.
Return JSON only: {"items":[{"id":0,"label":"neutral","reason_ko":"짧은 한국어 판정 근거","translations":{"current_user":"...","agent_response":"...","next_user":"..."}}]}.
Each input id must appear exactly once. Do not omit or add entries. The reason should be one short Korean sentence.
"""


def load_rows(path: Path, split: str, n: int, selection: str, seed: int) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {path}")
    rows: list[dict] = []
    splits = Counter()
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_split = row.get("split")
            splits[str(row_split)] += 1
            if row_split != split:
                continue
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in
                       ("user_utterance", "agent_response", "next_user_utterance")):
                continue
            if "conv_id" not in row or "turn_id" not in row:
                raise ValueError(f"Missing conv_id/turn_id at line {line_number}")
            rows.append(row)
            if selection == "first" and len(rows) == n:
                break  # fastest: stop reading as soon as 100 usable train samples are found
    if selection == "random":
        rows = random.Random(seed).sample(rows, min(n, len(rows)))
    if not rows:
        raise ValueError(f"No valid {split} rows found. Seen splits: {dict(splits)}")
    return rows


def validate_items(data: dict, expected_ids: list[int]) -> list[dict]:
    items = data.get("items")
    if not isinstance(items, list) or len(items) != len(expected_ids):
        raise ValueError("Response items count does not match request")
    by_id = {}
    for item in items:
        if not isinstance(item, dict) or type(item.get("id")) is not int:
            raise ValueError("Missing/integer id")
        idx = item["id"]
        if idx in by_id or idx not in expected_ids:
            raise ValueError(f"Duplicate or unexpected id {idx}")
        if item.get("label") not in LABELS:
            raise ValueError(f"Invalid label for id {idx}: {item.get('label')}")
        translations = item.get("translations")
        if not isinstance(translations, dict) or any(
            not isinstance(translations.get(k), str) or not translations[k].strip()
            for k in ("current_user", "agent_response", "next_user")
        ):
            raise ValueError(f"Incomplete Korean translations for id {idx}")
        if not isinstance(item.get("reason_ko"), str):
            raise ValueError(f"Missing reason_ko for id {idx}")
        by_id[idx] = item
    return [by_id[i] for i in expected_ids]


def call_batch(client: OpenAI, model: str, batch: list[dict], retries: int) -> list[dict]:
    request_items = [
        {"id": item["sample_id"], "current_user": item["user_utterance"],
         "agent_response": item["agent_response"], "next_user": item["next_user_utterance"]}
        for item in batch
    ]
    ids = [item["sample_id"] for item in batch]
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps({"items": request_items}, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Empty LLM response")
            return validate_items(json.loads(content), ids)
        except Exception as exc:
            if attempt >= retries:
                raise RuntimeError(f"Batch ids={ids} failed after {retries + 1} attempts") from exc
            delay = min(2 ** attempt * 2, 20)
            print(f"Retry {attempt + 1}/{retries}: {type(exc).__name__}: {exc}; sleep {delay}s", flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def read_existing(path: Path) -> dict[int, dict]:
    completed = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    record = json.loads(line)
                    completed[int(record["sample_id"])] = record
    return completed


def make_log(records: list[dict], args: argparse.Namespace) -> str:
    counts = Counter(record["llm_label"] for record in records)
    lines = [
        "ESConv LLM Valence Audit (LLM annotations, not ground truth)", "=" * 100,
        f"Input: {args.input}", f"Split: {args.split} | Selection: {args.selection} | Model: {args.model}",
        f"Completed: {len(records)} | Label distribution: {dict(counts)}", "",
    ]
    for i, record in enumerate(records, 1):
        tr = record["translations_ko"]
        lines += [
            "-" * 100,
            f"[{i:03d}] conv_id={record['conv_id']} turn_id={record['turn_id']} | LLM LABEL: {record['llm_label'].upper()}",
            f"Reason: {record['reason_ko']}", "",
            "[Original triple]",
            f"CURRENT USER: {record['user_utterance']}",
            f"AGENT RESPONSE: {record['agent_response']}",
            f"NEXT USER: {record['next_user_utterance']}", "",
            "[한국어 번역]",
            f"현재 사용자: {tr['current_user']}",
            f"에이전트 응답: {tr['agent_response']}",
            f"다음 사용자: {tr['next_user']}", "",
        ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set")
    if args.num_samples < 1 or args.batch_size < 1:
        raise ValueError("num-samples and batch-size must be >= 1")
    rows = load_rows(args.input, args.split, args.num_samples, args.selection, args.seed)
    selected = [dict(row, sample_id=i) for i, row in enumerate(rows)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = args.output_dir / "selected_samples.json"
    result_path = args.output_dir / "llm_annotations.jsonl"
    # Keep the same selection across resumes; refuse silently mixing a different sample set.
    signature = [{"sample_id": r["sample_id"], "conv_id": str(r["conv_id"]),
                  "turn_id": str(r["turn_id"])} for r in selected]
    if selection_path.exists():
        previous = json.loads(selection_path.read_text(encoding="utf-8"))
        if previous != signature:
            raise ValueError("Existing selection differs. Use another --output-dir or remove old results.")
    else:
        selection_path.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    completed = read_existing(result_path)
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    for start in range(0, len(selected), args.batch_size):
        batch = [r for r in selected[start:start + args.batch_size] if r["sample_id"] not in completed]
        if not batch:
            continue
        annotated = call_batch(client, args.model, batch, args.retries)
        with result_path.open("a", encoding="utf-8") as out:
            for row, label in zip(batch, annotated):
                record = {
                    "sample_id": row["sample_id"], "dataset": "esconv", "split": args.split,
                    "conv_id": str(row["conv_id"]), "turn_id": str(row["turn_id"]),
                    "user_utterance": row["user_utterance"], "agent_response": row["agent_response"],
                    "next_user_utterance": row["next_user_utterance"],
                    "llm_label": label["label"], "reason_ko": label["reason_ko"],
                    "translations_ko": label["translations"], "annotator": args.model,
                    "source": "llm_annotation_not_ground_truth",
                }
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                completed[row["sample_id"]] = record
        print(f"Completed {len(completed)}/{len(selected)}", flush=True)
    records = [completed[i] for i in range(len(selected))]
    counts = Counter(r["llm_label"] for r in records)
    summary = {"input": str(args.input), "split": args.split, "model": args.model,
               "selection": args.selection, "seed": args.seed, "total": len(records),
               "counts": dict(counts), "negative_rate": counts["negative"] / len(records),
               "note": "LLM reference labels are not human ground truth."}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output_dir / "llm_inspection.log").write_text(make_log(records, args), encoding="utf-8")
    negative_records = [r for r in records if r["llm_label"] == "negative"]
    (args.output_dir / "negative_inspection.log").write_text(make_log(negative_records, args), encoding="utf-8")
    print(f"Label counts: {dict(counts)}")
    print(f"Full log: {args.output_dir / 'llm_inspection.log'}")
    print(f"Negative-only log: {args.output_dir / 'negative_inspection.log'}")
    print(f"Machine-readable labels: {result_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("dialogue_policy/data/processed/esconv_interactions.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("dataset/check/logs/esconv_llm_valence"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--selection", choices=("first", "random"), default="first")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--retries", type=int, default=3)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

"""Repair flagged CONVERSE Swedish->English translations using OpenAI API.

Input: dataset/data/converse/en/{translation_review.jsonl,translation_cache.jsonl,
  engagement_{train,val,test}.jsonl,converse_triples_{train,val,test}.jsonl}
Output: en/repaired/ (never overwrites inputs).

Install: pip install openai python-dotenv
Dry run: python dataset/engagement/repair_converse_llm.py --dry-run
Execute: python dataset/engagement/repair_converse_llm.py --model gpt-4.1-mini
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

FILES = [f"engagement_{s}.jsonl" for s in ("train", "val", "test")] + [
    f"converse_triples_{s}.jsonl" for s in ("train", "val", "test")
]
TURN_PAIRS = [("text_original", "text_en")]
TRIPLE_PAIRS = [("user_utterance_original", "user_utterance_en"),
                ("agent_response_original", "agent_response_en"),
                ("next_user_utterance_original", "next_user_utterance_en")]
SYSTEM = """You are a careful Swedish-to-English translator for a conversational engagement research dataset.
Translate the supplied Swedish utterance into English faithfully. Preserve content, order,
repetitions, hesitation markers (eh, um), self-corrections, incomplete thoughts, and informal tone.
Do not summarize, add information, smooth away disfluencies, or invent repeated words.
Return only the English translation, no commentary or quotation marks."""


def key_for(source: str) -> str:
    # Exactly matches translate_converse_v2/v3.
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input missing: {path}")
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSONL {path}:{line_no}") from e
    return rows


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError as e:
        raise RuntimeError("Install dependencies: pip install openai python-dotenv") from e
    # Supports invocation from project root or from dataset/engagement.
    script = Path(__file__).resolve()
    for p in [Path.cwd(), *Path.cwd().parents, script.parent, *script.parents]:
        env_path = p / ".env"
        if env_path.is_file():
            load_dotenv(env_path, override=False)
            return
    load_dotenv(override=False)


def translate(client, model: str, source: str, retries: int) -> str:
    for attempt in range(retries + 1):
        try:
            result = client.chat.completions.create(
                model=model,
                temperature=0,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": source}],
            )
            translation = (result.choices[0].message.content or "").strip()
            if not translation:
                raise ValueError("Empty translation")
            return translation
        except Exception as exc:
            if attempt >= retries:
                raise RuntimeError(f"Translation failed after {retries+1} attempts") from exc
            wait = min(30, (2 ** attempt) + random.random())
            print(f"  API retry {attempt+1}/{retries} after {wait:.1f}s: {type(exc).__name__}")
            time.sleep(wait)
    raise AssertionError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("dataset/data/reaction/converse/en"))
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-items", type=int, default=0, help="0 means all flagged items")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()
    if args.max_items < 0 or args.retries < 0:
        ap.error("--max-items and --retries must be nonnegative")

    data_dir = args.data_dir.resolve()
    output_dir = (args.output_dir or (data_dir / "repaired")).resolve()
    if output_dir == data_dir:
        ap.error("Output directory must differ from input directory")

    review = read_jsonl(data_dir / "translation_review.jsonl")
    cache_rows = read_jsonl(data_dir / "translation_cache.jsonl")
    files = {name: read_jsonl(data_dir / name) for name in FILES}
    cached = {}
    for row in cache_rows:
        k = row.get("key")
        if k and row.get("status") == "ok" and isinstance(row.get("translation"), str) and row["translation"].strip():
            cached[k] = row["translation"].strip()

    targets = {}
    for row in review:
        source = row.get("source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Review item lacks source text")
        k = key_for(source)
        if row.get("key") != k:
            raise ValueError(f"Review SHA256 mismatch for source: {source[:80]!r}")
        if k in targets and targets[k] != source:
            raise ValueError(f"Conflicting source for key {k}")
        targets[k] = source

    # Validate that every flagged utterance occurs in at least one actual field.
    occurrences = Counter()
    for name, rows in files.items():
        pairs = TURN_PAIRS if name.startswith("engagement_") else TRIPLE_PAIRS
        for row in rows:
            for original_field, _ in pairs:
                src = row.get(original_field)
                if isinstance(src, str):
                    k = key_for(src)
                    if k in targets:
                        occurrences[k] += 1
    missing = set(targets) - set(occurrences)
    if missing:
        raise ValueError(f"{len(missing)} review sources do not occur in the six data files")

    # Resume state is stored separately from original NLLB cache.
    repair_cache_path = output_dir / "llm_repair_cache.jsonl"
    repairs = {}
    if repair_cache_path.exists():
        for row in read_jsonl(repair_cache_path):
            if row.get("key") in targets and row.get("source") == targets[row["key"]] and row.get("translation"):
                repairs[row["key"]] = row["translation"]

    print(f"Data dir: {data_dir}")
    print(f"Flagged unique sources: {len(targets)}; affected field occurrences: {sum(occurrences.values())}")
    print(f"Previously repaired: {len(repairs)}; NLLB cached: {len(cached)}")
    pending = [(k, src) for k, src in targets.items() if k not in repairs]
    if args.max_items:
        pending = pending[:args.max_items]
    print(f"API requests in this run: {len(pending)}")
    if args.dry_run:
        for i, (k, src) in enumerate(pending, 1):
            print(f"  {i:02d} {k[:10]} {len(src)} chars; occurrences={occurrences[k]}")
        return

    if pending:
        load_env()
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY not found in .env or environment")
        from openai import OpenAI
        client = OpenAI()
        for i, (k, src) in enumerate(pending, 1):
            print(f"[{i}/{len(pending)}] translating {k[:12]} ({len(src)} chars)")
            try:
                en = translate(client, args.model, src, args.retries)
            except Exception as exc:
                print(f"FAILED {k[:12]}: {exc}; prior successes remain in repair cache")
                continue
            row = {"key": k, "source": src, "translation": en, "status": "ok", "model": args.model}
            append_jsonl(repair_cache_path, row)
            repairs[k] = en

    # Use corrected translation wherever it appears; other translations unchanged.
    repaired_files = {}
    updated_fields = 0
    remaining_fields = 0
    for name, rows in files.items():
        pairs = TURN_PAIRS if name.startswith("engagement_") else TRIPLE_PAIRS
        new_rows = []
        for original in rows:
            row = dict(original)
            for original_field, en_field in pairs:
                src = row.get(original_field)
                if not isinstance(src, str) or not src.strip():
                    continue
                k = key_for(src)
                if k in repairs:
                    if row.get(en_field) != repairs[k]:
                        updated_fields += 1
                    row[en_field] = repairs[k]
                if not isinstance(row.get(en_field), str) or not row[en_field].strip():
                    remaining_fields += 1
            new_rows.append(row)
        repaired_files[name] = new_rows

    for name, rows in repaired_files.items():
        write_jsonl_atomic(output_dir / name, rows)

    # Export merged cache compatible with NLLB cache schema, leaving original untouched.
    merged = {row["key"]: row for row in cache_rows if row.get("key")}
    for k, en in repairs.items():
        merged[k] = {"key": k, "translation": en, "status": "ok", "model": "llm_repair"}
    write_jsonl_atomic(output_dir / "translation_cache.jsonl", list(merged.values()))
    outstanding = [{"key": k, "source": src} for k, src in targets.items() if k not in repairs]
    write_jsonl_atomic(output_dir / "translation_review_remaining.jsonl", outstanding)
    summary = {
        "review_unique": len(targets), "repaired_unique": len(repairs),
        "remaining_unique": len(outstanding), "updated_fields": updated_fields,
        "untranslated_fields": remaining_fields, "complete": remaining_fields == 0 and not outstanding,
        "output_dir": str(output_dir), "files": {name: len(rows) for name, rows in repaired_files.items()},
    }
    (output_dir / "repair_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if outstanding or remaining_fields:
        print("INCOMPLETE: inspect translation_review_remaining.jsonl and rerun before training.")
    else:
        print("All flagged sources repaired and all translation fields populated. Manual quality review is still recommended.")


if __name__ == "__main__":
    main()

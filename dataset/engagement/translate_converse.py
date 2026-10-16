"""CONVERSE Swedish -> English translation with NLLB-200.

Install in Colab: pip install -q transformers sentencepiece accelerate tqdm
Run from repository root:
 python dataset/engagement/translate_converse.py --data-dir dataset/data/reaction/converse --limit 100
 python dataset/engagement/translate_converse.py --data-dir dataset/data/reaction/converse
"""
import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = "facebook/nllb-200-distilled-600M"
PAIRS = [("text_original", "text_en")]
TRIPLE_PAIRS = [
    ("user_utterance_original", "user_utterance_en"),
    ("agent_response_original", "agent_response_en"),
    ("next_user_utterance_original", "next_user_utterance_en"),
]
FILES = [f"engagement_{s}.jsonl" for s in ("train", "val", "test")] + [
    f"converse_triples_{s}.jsonl" for s in ("train", "val", "test")
]


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def save_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache(path):
    cache = {}
    if path.exists():
        for item in read_jsonl(path):
            cache[item["key"]] = item["translation"]
    return cache


def chunk_text(text, tokenizer, max_source_tokens):
    """Split long speech without truncating source tokens; prefer punctuation then words."""
    # Most CONVERSE turns have little punctuation. Word-based greedy packing is robust.
    words = re.findall(r"\S+", text)
    chunks, current = [], []
    for word in words:
        candidate = " ".join(current + [word])
        if len(tokenizer.encode(candidate, add_special_tokens=True)) <= max_source_tokens:
            current.append(word)
            continue
        if current:
            chunks.append(" ".join(current))
            current = []
        # Rare extremely long uninterrupted token: split into characters safely.
        if len(tokenizer.encode(word, add_special_tokens=True)) > max_source_tokens:
            chars = ""
            for char in word:
                if len(tokenizer.encode(chars + char, add_special_tokens=True)) > max_source_tokens:
                    if chars:
                        chunks.append(chars)
                    chars = char
                else:
                    chars += char
            if chars:
                chunks.append(chars)
        else:
            current = [word]
    if current:
        chunks.append(" ".join(current))
    return chunks


def collect_files(data_dir):
    # Also accept the original archive's wrapper folder if user extracted it as-is.
    if not (data_dir / FILES[0]).exists() and (data_dir / "converse_engagement_v0" / FILES[0]).exists():
        data_dir = data_dir / "converse_engagement_v0"
    paths = [data_dir / name for name in FILES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing input JSONL files:\n" + "\n".join(missing))
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/data/reaction/converse"))
    parser.add_argument("--output-dir", type=Path, default='/content/drive/MyDrive/Final_project/dataset/data/reaction/converse/translated')
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-source-tokens", type=int, default=320)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Translate first N unique utterances (pilot); 0 means all")
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--rebuild-only", action="store_true", help="Use existing cache to regenerate output without model")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.max_source_tokens < 16:
        parser.error("--max-source-tokens must be >= 16")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    paths = collect_files(args.data_dir)
    output_dir = args.output_dir or (args.data_dir / "translated")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.cache or (output_dir / "translation_cache.jsonl")
    cache = load_cache(cache_path)
    rows_by_file = {p.name: list(read_jsonl(p)) for p in paths}
    unique = {}
    for name, rows in rows_by_file.items():
        pairs = TRIPLE_PAIRS if name.startswith("converse_triples") else PAIRS
        for row in rows:
            for source, _ in pairs:
                text = row.get(source)
                if isinstance(text, str) and text.strip():
                    unique.setdefault(key(text), text)
    pending = [(k, text) for k, text in unique.items() if k not in cache]
    if args.limit:
        pending = pending[:args.limit]
    logging.info("Unique utterances=%s; cached=%s; to translate=%s", len(unique), len(cache), len(pending))

    if pending and not args.rebuild_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info("Using device=%s, model=%s", device, args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model, src_lang="swe_Latn")
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
        target_id = tokenizer.convert_tokens_to_ids("eng_Latn")
        if target_id == tokenizer.unk_token_id:
            raise ValueError("Model does not support eng_Latn target language")
        with cache_path.open("a", encoding="utf-8") as cache_file:
            for k, text in tqdm(pending, desc="Translating unique turns"):
                chunks = chunk_text(text, tokenizer, args.max_source_tokens)
                translated_chunks = []
                # For memory stability, translate each long turn in bounded batches.
                for start in range(0, len(chunks), args.batch_size):
                    batch = chunks[start:start + args.batch_size]
                    tokens = tokenizer(batch, return_tensors="pt", padding=True, truncation=False).to(device)
                    with torch.inference_mode():
                        generated = model.generate(
                            **tokens,
                            forced_bos_token_id=target_id,
                            max_new_tokens=args.max_new_tokens,
                            num_beams=4,
                        )
                    translated_chunks.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
                translation = " ".join(translated_chunks).strip()
                if not translation:
                    raise RuntimeError(f"Empty translation for utterance {k}")
                cache_file.write(json.dumps({"key": k, "translation": translation}, ensure_ascii=False) + "\n")
                cache_file.flush()
                cache[k] = translation
    elif pending:
        logging.warning("%s utterances absent from cache; leaving those English fields null", len(pending))

    translated_count = 0
    missing_count = 0
    for name, rows in rows_by_file.items():
        pairs = TRIPLE_PAIRS if name.startswith("converse_triples") else PAIRS
        for row in rows:
            for source, dest in pairs:
                original = row.get(source)
                if not isinstance(original, str) or not original.strip():
                    row[dest] = None
                    continue
                translation = cache.get(key(original))
                row[dest] = translation
                translated_count += translation is not None
                missing_count += translation is None
        save_jsonl(output_dir / name, rows)
    stats = {
        "model": args.model,
        "unique_utterances": len(unique),
        "unique_translated": sum(k in cache for k in unique),
        "translated_fields": translated_count,
        "untranslated_fields": missing_count,
        "complete": missing_count == 0,
        "files": {name: len(rows) for name, rows in rows_by_file.items()},
    }
    (output_dir / "translation_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("Finished. %s", stats)
    if missing_count:
        logging.warning("INCOMPLETE translation. Do not use as final training data until untranslated_fields=0")


if __name__ == "__main__":
    main()

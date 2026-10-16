"""CONVERSE Swedish->English NLLB translation, v2 (Colab GPU).

pip install -q transformers sentencepiece accelerate tqdm
python dataset/engagement/translate_converse.py --data-dir dataset/data/reaction/converse --limit 100
python dataset/engagement/translate_converse.py --data-dir dataset/data/reaction/converse

Writes translated_v2/ by default. Does not reuse v1 cache or overwrite original files.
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
SPLITS = ("train", "val", "test")
FILES = [f"engagement_{s}.jsonl" for s in SPLITS] + [f"converse_triples_{s}.jsonl" for s in SPLITS]
TURN_PAIRS = [("text_original", "text_en")]
TRIPLE_PAIRS = [("user_utterance_original", "user_utterance_en"),
                ("agent_response_original", "agent_response_en"),
                ("next_user_utterance_original", "next_user_utterance_en")]


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache(path):
    cache = {}
    if path.exists():
        for item in read_jsonl(path):
            if item.get("status") == "ok" and item.get("translation"):
                cache[item["key"]] = item["translation"]
    return cache


def split_chunks(text, tokenizer, max_tokens):
    """Greedy word packing; never silently truncate the Swedish source."""
    words = text.split()
    chunks, current = [], []
    for word in words:
        candidate = " ".join(current + [word])
        if len(tokenizer.encode(candidate, add_special_tokens=True)) <= max_tokens:
            current.append(word)
            continue
        if current:
            chunks.append(" ".join(current))
            current = []
        if len(tokenizer.encode(word, add_special_tokens=True)) <= max_tokens:
            current = [word]
        else:
            # Extremely long unbroken strings: split by characters.
            buf = ""
            for ch in word:
                if buf and len(tokenizer.encode(buf + ch, add_special_tokens=True)) > max_tokens:
                    chunks.append(buf)
                    buf = ch
                else:
                    buf += ch
            if buf:
                chunks.append(buf)
    if current:
        chunks.append(" ".join(current))
    return chunks


def suspicious(source, target):
    """Heuristics for review, not proof of mistranslation."""
    if not target.strip():
        return "empty"
    src_words = source.split()
    tgt_words = target.split()
    if len(tgt_words) > max(24, len(src_words) * 3.5 + 12):
        return "length_expansion"
    if len(src_words) >= 20 and len(tgt_words) < len(src_words) * 0.20:
        return "possible_omission"
    tokens = re.findall(r"\w+", target.lower())
    if len(tokens) >= 12:
        # Detect a repeated 1-4-token pattern, e.g. Hey, hey, hey...
        for n in range(1, 5):
            for i in range(len(tokens) - n * 6 + 1):
                pattern = tokens[i:i+n]
                if all(tokens[i+j*n:i+(j+1)*n] == pattern for j in range(1, 6)):
                    return "repetition_loop"
    return None


def translate_chunks_batch(chunks, tokenizer, model, device, target_id, output_cap, batch_size):
    """GPU batched generation. Return translations in original chunk order."""
    output = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=False).to(device)
        # One budget for the batch, based on the longest unpadded source.
        lengths = encoded["attention_mask"].sum(dim=1).tolist()
        budget = min(output_cap, max(24, int(max(lengths) * 2.0) + 20))
        with torch.inference_mode():
            ids = model.generate(
                **encoded,
                forced_bos_token_id=target_id,
                max_new_tokens=budget,
                num_beams=4,
                repetition_penalty=1.12,
                early_stopping=True,
            )
        output.extend(t.strip() for t in tokenizer.batch_decode(ids, skip_special_tokens=True))
    return output


def translate_pending_batch(pending, tokenizer, model, device, target_id, chunk_tokens, output_cap, batch_size):
    """Translate multiple utterances together; retain per-utterance issues and order."""
    chunks, owners = [], []
    for owner, (_, source) in enumerate(pending):
        for chunk_index, chunk in enumerate(split_chunks(source, tokenizer, chunk_tokens)):
            chunks.append(chunk)
            owners.append((owner, chunk_index))
    translations = translate_chunks_batch(chunks, tokenizer, model, device, target_id, output_cap, batch_size)
    grouped = [[] for _ in pending]
    issues = [[] for _ in pending]
    for chunk, translated, (owner, chunk_index) in zip(chunks, translations, owners):
        problem = suspicious(chunk, translated)
        if problem and len(chunk.split()) > 8:
            smaller = split_chunks(chunk, tokenizer, max(16, chunk_tokens // 2))
            if len(smaller) > 1:
                retried = translate_chunks_batch(smaller, tokenizer, model, device, target_id, output_cap, batch_size)
                if not any(suspicious(src, tgt) for src, tgt in zip(smaller, retried)):
                    translated = " ".join(retried)
                    problem = None
        if problem:
            issues[owner].append({"chunk": chunk_index, "reason": problem,
                                  "source": chunk[:300], "translation": translated[:400]})
        grouped[owner].append(translated)
    return [(" ".join(group).strip(), issue) for group, issue in zip(grouped, issues)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("dataset/data/reaction/converse"))
    ap.add_argument("--output-dir", type=Path, default='/content/drive/MyDrive/Final_project/dataset/data/reaction/converse/translated_v2')
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--limit", type=int, default=0, help="Number of NEW unique utterances to translate; 0 = all")
    ap.add_argument("--max-source-tokens", type=int, default=96)
    ap.add_argument("--max-new-tokens", type=int, default=256, help="Maximum output cap per chunk; actual budget adapts to input")
    ap.add_argument("--batch-size", type=int, default=8, help="GPU inference batch size (try 4/8/16)")
    ap.add_argument("--flush-every", type=int, default=8, help="Number of unique utterances processed per cache flush")
    ap.add_argument("--rebuild-only", action="store_true")
    ap.add_argument("--retry-flagged", action="store_true", help="Retry previously flagged texts on this run")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.max_source_tokens < 16 or args.max_new_tokens < 16 or args.limit < 0 or args.batch_size < 1 or args.flush_every < 1:
        ap.error("Invalid max token or limit argument")

    data_dir = args.data_dir
    if not (data_dir / FILES[0]).exists() and (data_dir / "converse_engagement_v0" / FILES[0]).exists():
        data_dir = data_dir / "converse_engagement_v0"
    missing = [str(data_dir / n) for n in FILES if not (data_dir / n).exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))
    output_dir = args.output_dir or (data_dir / "translated_v2")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / "translation_cache.jsonl"
    flagged_path = output_dir / "translation_review.jsonl"
    cache = load_cache(cache_path)
    flagged_keys = {r["key"] for r in read_jsonl(flagged_path)} if flagged_path.exists() else set()
    if args.retry_flagged:
        flagged_keys = set()
    rows_by_file = {name: list(read_jsonl(data_dir / name)) for name in FILES}
    unique = {}
    for name, rows in rows_by_file.items():
        pairs = TRIPLE_PAIRS if name.startswith("converse_triples") else TURN_PAIRS
        for row in rows:
            for src, _ in pairs:
                s = row.get(src)
                if isinstance(s, str) and s.strip():
                    unique.setdefault(text_key(s), s)
    pending = [(k, s) for k, s in unique.items() if k not in cache and k not in flagged_keys]
    if args.limit:
        pending = pending[:args.limit]
    logging.info("Unique=%d; cached=%d; flagged=%d; pending this run=%d", len(unique), len(cache), len(flagged_keys), len(pending))

    if pending and not args.rebuild_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info("Device=%s model=%s", device, args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model, src_lang="swe_Latn")
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
        target_id = tokenizer.convert_tokens_to_ids("eng_Latn")
        if target_id == tokenizer.unk_token_id:
            raise ValueError("Target language eng_Latn not supported")
        with cache_path.open("a", encoding="utf-8") as ok_file, flagged_path.open("a", encoding="utf-8") as bad_file:
            for start in tqdm(range(0, len(pending), args.flush_every), desc="Translating utterance groups"):
                group = pending[start:start + args.flush_every]
                outputs = translate_pending_batch(group, tokenizer, model, device, target_id,
                                                  args.max_source_tokens, args.max_new_tokens,
                                                  args.batch_size)
                for (k, source), (translation, issues) in zip(group, outputs):
                    if issues:
                        bad_file.write(json.dumps({"key": k, "source": source, "translation": translation,
                                                   "issues": issues}, ensure_ascii=False) + "\n")
                        flagged_keys.add(k)
                    else:
                        ok_file.write(json.dumps({"key": k, "translation": translation,
                                                  "status": "ok"}, ensure_ascii=False) + "\n")
                        cache[k] = translation
                ok_file.flush()
                bad_file.flush()

    filled = missing_fields = 0
    for name, rows in rows_by_file.items():
        pairs = TRIPLE_PAIRS if name.startswith("converse_triples") else TURN_PAIRS
        for row in rows:
            for src, dest in pairs:
                s = row.get(src)
                if not isinstance(s, str) or not s.strip():
                    row[dest] = None
                    continue
                row[dest] = cache.get(text_key(s))
                if row[dest] is None:
                    missing_fields += 1
                else:
                    filled += 1
        write_jsonl(output_dir / name, rows)
    summary = {"model": args.model, "unique_utterances": len(unique),
               "unique_translated": sum(k in cache for k in unique),
               "flagged_unique": sum(k in flagged_keys for k in unique),
               "translated_fields": filled, "untranslated_fields": missing_fields,
               "complete": missing_fields == 0,
               "files": {n: len(rows) for n, rows in rows_by_file.items()}}
    (output_dir / "translation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logging.info("Summary: %s", summary)
    if missing_fields:
        logging.warning("INCOMPLETE: do not train until untranslated_fields=0; inspect translation_review.jsonl")


if __name__ == "__main__":
    main()

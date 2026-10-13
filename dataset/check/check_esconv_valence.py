"""Inspect 15 ESConv train interactions predicted as negative by the EmoWOZ valence model.

Run from project root:
python -m dataset.check.check_esconv_valence \
  --input dialogue_policy/data/processed/esconv_interactions.jsonl \
  --checkpoint /content/drive/MyDrive/Final_project/dataset/data/models/valence/weighted/best.pt

Requires dataset.valence.train.MiniLMValence and its dependencies.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from dataset.valence.train import MiniLMValence

LABELS = ('negative', 'neutral', 'positive')


def load_train_rows(path: Path, split: str, allow_missing_split: bool) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Interaction JSONL not found: {path}')
    rows = []
    split_counts = Counter()
    with path.open(encoding='utf-8') as file:
        for line_no, line in enumerate(file, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{line_no}: expected JSON object')
            row_split = row.get('split')
            split_counts[str(row_split)] += 1
            if row_split is None and not allow_missing_split:
                raise ValueError(
                    f'{path}:{line_no}: split missing/null. To intentionally treat all rows as train, '
                    'pass --allow-missing-split (only if this file contains train rows exclusively).'
                )
            if row_split is not None and str(row_split) != split:
                continue
            utterance = row.get('next_user_utterance')
            if not isinstance(utterance, str) or not utterance.strip():
                continue  # no observable next user utterance
            for field in ('conv_id', 'turn_id'):
                if field not in row:
                    raise ValueError(f'{path}:{line_no}: missing {field}')
            rows.append(row)
    if not rows:
        raise ValueError(f'No usable interactions for split={split!r}; observed split values: {dict(split_counts)}')
    print(f'Input split distribution: {dict(split_counts)}', flush=True)
    return rows


def run(args: argparse.Namespace) -> dict:
    if args.sample_size < 1 or args.batch_size < 1:
        raise ValueError('sample-size and batch-size must be positive')
    rows = load_train_rows(args.input, args.split, args.allow_missing_split)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model_id = checkpoint.get('model_id', 'sentence-transformers/all-MiniLM-L6-v2')
    model = MiniLMValence(model_id=model_id, unfrozen_layers=int(checkpoint.get('unfrozen_layers', 3)))
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    max_length = int(checkpoint.get('max_length', 128))
    all_predictions = []
    print(f'Loaded {len(rows)} interactions; model={model_id}; device={device}', flush=True)
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            encoded = tokenizer(
                [r['next_user_utterance'] for r in batch],
                padding=True, truncation=True, max_length=max_length, return_tensors='pt',
            )
            logits = model(**{k: v.to(device) for k, v in encoded.items()})
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            for row, p in zip(batch, probs):
                pred = int(max(range(3), key=lambda i: p[i]))
                all_predictions.append({
                    'dataset': row.get('dataset', 'esconv'),
                    'conv_id': str(row['conv_id']), 'turn_id': str(row['turn_id']),
                    'split': row.get('split', args.split),
                    'user_utterance': row.get('user_utterance'),
                    'agent_response': row.get('agent_response'),
                    'next_user_utterance': row['next_user_utterance'],
                    'predicted_label': pred, 'predicted_name': LABELS[pred],
                    'probabilities': {name: round(float(p[i]), 6) for i, name in enumerate(LABELS)},
                })
            if (start // args.batch_size + 1) % 50 == 0:
                print(f'Processed {min(start + args.batch_size, len(rows))}/{len(rows)}', flush=True)
    counts = Counter(r['predicted_name'] for r in all_predictions)
    negatives = [r for r in all_predictions if r['predicted_label'] == 0]
    sampled = random.Random(args.seed).sample(negatives, min(args.sample_size, len(negatives)))
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'input': str(args.input), 'checkpoint': str(args.checkpoint), 'split': args.split,
        'total_scored': len(all_predictions), 'predicted_counts': dict(counts),
        'negative_rate': len(negatives) / len(all_predictions),
        'sample_size': len(sampled), 'seed': args.seed,
        'note': 'Predicted classes are not ESConv ground-truth labels.',
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    for filename, records in (('all_predictions.jsonl', all_predictions), ('negative_predictions.jsonl', negatives), ('negative_samples_15.jsonl', sampled)):
        with (out_dir / filename).open('w', encoding='utf-8') as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + '\n')
    log = [
        'ESConv Valence Negative Inspection', '=' * 85,
        f'Input: {args.input}', f'Checkpoint: {args.checkpoint}',
        f'Split: {args.split} | Evaluated: {len(all_predictions)} | Device: {device}',
        f'Predicted distribution: {dict(counts)}',
        f'Negative prediction rate: {summary["negative_rate"]:.2%}',
        f'Sampled {len(sampled)} negative predictions (seed={args.seed})',
        'NOTE: These are model predictions, not verified ESConv emotion labels.',
    ]
    for index, item in enumerate(sampled, 1):
        log.extend([
            '', '-' * 85,
            f'[{index:02d}] conv_id={item["conv_id"]} turn_id={item["turn_id"]}',
            f'Prediction: {item["predicted_name"]} | probabilities={item["probabilities"]}',
            f'CURRENT USER: {item["user_utterance"]}',
            f'AGENT RESPONSE: {item["agent_response"]}',
            f'NEXT USER (CLASSIFIED): {item["next_user_utterance"]}',
        ])
    log_path = out_dir / 'negative_inspection.log'
    log_path.write_text('\n'.join(log) + '\n', encoding='utf-8')
    print(f'Predicted counts: {dict(counts)} | Negative rate: {summary["negative_rate"]:.2%}')
    print(f'Inspection log: {log_path}')
    print(f'Full predictions: {out_dir / "all_predictions.jsonl"}')
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('dialogue_policy/data/processed/esconv_interactions.jsonl'))
    parser.add_argument('--checkpoint', type=Path, default=Path('/content/drive/MyDrive/Final_project/dataset/data/models/valence/weighted/best.pt'))
    parser.add_argument('--output-dir', type=Path, default=Path('/content/drive/MyDrive/Final_project/dataset/check/logs/esconv_valence'))
    parser.add_argument('--split', default='train')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--sample-size', type=int, default=15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--allow-missing-split', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()

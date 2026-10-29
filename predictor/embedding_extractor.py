"""Extract frozen context and action embeddings for the integrated reaction dataset.

Run from Final_project root: python -m predictor.embedding_extractor ...
R3/R4 model module paths are configurable; no dataset package imports here.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from predictor.data import sample_key

DEFAULT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'


def load_rows(path):
    rows, seen = [], set()
    with Path(path).open(encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('split') not in ('train', 'val', 'test'):
                continue
            key = sample_key(row)
            if key in seen:
                raise ValueError(f'Duplicate key at line {n}: {key}')
            seen.add(key)
            if not row.get('agent_response', '').strip():
                raise ValueError(f'Empty agent_response at {key}')
            context = row.get('context')
            if not context or context[-1] != {'role': 'user', 'text': row['current_user']}:
                raise ValueError(f'Invalid context/current_user at {key}')
            rows.append(row)
    if not rows:
        raise ValueError('No train/val/test rows found')
    return rows


def context_text(row):
    # Context includes current_user. Preserve role and order; never include next_user.
    return '\n'.join(f"{turn['role']}: {turn['text']}" for turn in row['context'])


def load_encoder(kind, checkpoint, module_name, device):
    if kind == 'r0':
        model = AutoModel.from_pretrained(DEFAULT_MODEL).to(device).eval()
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
        return model, tokenizer
    if not checkpoint:
        raise ValueError(f'--checkpoint is required for {kind}')
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if 'model_state_dict' not in ckpt:
        raise KeyError('Checkpoint lacks model_state_dict')
    config = ckpt.get('config', {})
    model_name = config.get('model_name', DEFAULT_MODEL)
    if not module_name:
        raise ValueError('--r3-module or --r4-module must identify the existing importable model module')
    module = importlib.import_module(module_name)
    if kind == 'r3':
        model = module.R3SupConModel(
            model_name=model_name,
            projection_dim=int(config.get('projection_dim', 128)),
            projection_hidden_dim=config.get('projection_hidden_dim'),
            projection_dropout=float(config.get('projection_dropout', 0.0)),
            train_encoder=False,
        )
    else:
        model = module.R4Encoder(
            model_name=model_name,
            projection_dim=int(config.get('projection_dim', 128)),
            projection_dropout=float(config.get('projection_dropout', 0.0)),
        )
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    return model.to(device).eval(), AutoTokenizer.from_pretrained(model_name)


def mean_pool(hidden, mask):
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)


@torch.inference_mode()
def encode(texts, kind, model, tokenizer, device, batch_size, max_length, output):
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                          max_length=max_length, return_tensors='pt')
        batch = {k: v.to(device) for k, v in batch.items()
                 if k in ('input_ids', 'attention_mask', 'token_type_ids')}
        if kind == 'r0':
            h = mean_pool(model(**batch).last_hidden_state, batch['attention_mask'])
            vector = torch.nn.functional.normalize(h, p=2, dim=-1)
        elif kind == 'r3':
            result = model(**batch)
            vector = result.h if output == 'h' else result.z
        else:
            h, z = model(**batch)
            vector = h if output == 'h' else z
        chunks.append(vector.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help='Integrated reaction_dataset.jsonl')
    parser.add_argument('--kind', choices=['context', 'r0', 'r3', 'r4'], required=True)
    parser.add_argument('--checkpoint', help='R3/R4 checkpoint .pt')
    parser.add_argument('--r3-module', default='dialogue_policy.data.r3.model',
                        help='Python import path of existing R3 model; edit if different')
    parser.add_argument('--r4-module', default='dialogue_policy.data.r4.model',
                        help='Python import path of existing R4 model; edit if different')
    parser.add_argument('--space', choices=['h', 'z'], default='h')
    parser.add_argument('--output', required=True, help='NPZ output path')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.batch_size <= 0 or args.max_length <= 0:
        parser.error('batch-size and max-length must be positive')
    rows = load_rows(args.dataset)
    kind = 'r0' if args.kind == 'context' else args.kind
    module_name = args.r3_module if kind == 'r3' else args.r4_module
    model, tokenizer = load_encoder(kind, args.checkpoint, module_name, torch.device(args.device))
    texts = [context_text(r) if args.kind == 'context' else r['agent_response'] for r in rows]
    keys = np.asarray([sample_key(r) for r in rows], dtype=str)
    embeddings = encode(texts, kind, model, tokenizer, torch.device(args.device),
                        args.batch_size, args.max_length, args.space)
    if len(embeddings) != len(keys) or not np.isfinite(embeddings).all():
        raise RuntimeError('Embedding count/finite check failed')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, keys=keys, embeddings=embeddings)
    print(f'Saved {output}: {embeddings.shape}, keys={len(keys)}, kind={args.kind}, space={args.space}')
    print('Split counts:', {s: sum(r['split'] == s for r in rows) for s in ('train', 'val', 'test')})


if __name__ == '__main__':
    main()

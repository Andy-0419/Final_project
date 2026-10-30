"""Run: python -m predictor.train --dataset ... --context-npz ... --action-npz ...

Run from Final_project root. Set KERAS_BACKEND=torch before Keras import.
Embeddings are produced separately by frozen R0/R3/R4 encoders.
"""
from __future__ import annotations
import os
os.environ.setdefault('KERAS_BACKEND', 'torch')
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from .data import load_reactions, load_embeddings, ReactionBatch
from .model import PredictorConfig, build_predictor
from .trainer import fit_predictor, predict_test, save_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help='Integrated reaction JSONL path')
    parser.add_argument('--context-npz', help='Frozen context embeddings (all splits); required for training')
    parser.add_argument('--diagnostics', action='store_true', help='Save dataset diagnostics before training')
    parser.add_argument('--diagnostics-only', action='store_true', help='Save dataset diagnostics without loading embeddings or training')
    parser.add_argument('--action-npz', help='Frozen action embeddings; omit for context-only')
    parser.add_argument('--output-dir', default='predictor/runs/r0')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-2)
    parser.add_argument('--patience', type=int, default=8)
    parser.add_argument('--num-blocks', type=int, default=1)
    parser.add_argument('--d-model', type=int, default=256)
    parser.add_argument('--d-ff', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--expansion-loss', choices=['huber', 'mse'], default='huber')
    parser.add_argument('--device', default=None, help='cpu or cuda; default auto')
    args = parser.parse_args()
    if not args.diagnostics_only and not args.context_npz:
        parser.error('--context-npz is required for training')
    if args.diagnostics or args.diagnostics_only:
        from .dataset_diagnostics import run_dataset_diagnostics
        report = run_dataset_diagnostics(args.dataset, args.output_dir)
        print('Dataset diagnostics:', Path(args.output_dir) / 'dataset_diagnostics.json')
        print('Integrity issue counts:', report['data_integrity']['severity_counts'])
        if args.diagnostics_only:
            return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    rows = {split: load_reactions(args.dataset, split=split) for split in ('train','val','test')}
    # Check no sample IDs overlap between splits.
    from .data import sample_key
    split_keys = {s: {sample_key(r) for r in rs} for s, rs in rows.items()}
    for a,b in (('train','val'), ('train','test'), ('val','test')):
        if split_keys[a] & split_keys[b]:
            raise ValueError(f'Split overlap between {a} and {b}')
    context = load_embeddings(args.context_npz)
    action = load_embeddings(args.action_npz) if args.action_npz else None
    batches = {s: ReactionBatch(rows[s], context, action, batch_size=args.batch_size,
                                shuffle=(s=='train'), seed=args.seed) for s in rows}
    first_key = sample_key(rows['train'][0])
    cfg = PredictorConfig(context_dim=len(context[first_key]),
                          action_dim=len(action[first_key]) if action is not None else 0,
                          d_model=args.d_model, d_ff=args.d_ff,
                          num_blocks=args.num_blocks, dropout=args.dropout)
    model = build_predictor(cfg, context_only=(action is None))
    settings = vars(args).copy()
    settings['model'] = vars(cfg)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    model, callbacks = fit_predictor(model, batches['train'], batches['val'],
                                     epochs=args.epochs, lr=args.lr,
                                     weight_decay=args.weight_decay,
                                     expansion_loss=args.expansion_loss,
                                     output_dir=out, patience=args.patience,
                                     device=args.device, config=settings)
    test_metrics, raw = predict_test(model, batches['test'],
                                      device=args.device or ('cuda' if torch.cuda.is_available() else 'cpu'),
                                      expansion_loss=args.expansion_loss)
    save_predictions(out / 'test_predictions.jsonl', rows['test'], raw, test_metrics)
    print('Best epoch:', callbacks.best_epoch)
    print('Test masked loss:', test_metrics['loss'])
    print('Test results:', out / 'test_predictions.jsonl')


if __name__ == '__main__':
    main()

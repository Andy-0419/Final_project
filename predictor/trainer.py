"""Masked multi-task training/evaluation. Requires KERAS_BACKEND=torch.

This module trains ONLY the predictor; frozen R0/R3/R4 embeddings are inputs.
Validation selects the checkpoint; test is evaluated once after restoring it.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import keras
from .losses import TASKS, multitask_loss
from .callbacks import TrainingCallbacks


def _check_backend():
    if keras.backend.backend() != 'torch':
        raise RuntimeError('This trainer requires KERAS_BACKEND=torch (set before importing keras).')


def build_optimizer(model, *, lr=3e-4, weight_decay=1e-2):
    _check_backend()
    # Keras 3 torch backend exposes torch Parameters. No encoder is in this model.
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=lr, weight_decay=weight_decay)


def _to_torch(batch, device):
    x, y, m = batch
    x = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k,v in x.items()}
    y = {k: torch.as_tensor(v, dtype=torch.long if k in ('valence','engagement') else torch.float32,
                            device=device) for k,v in y.items()}
    m = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k,v in m.items()}
    return x, y, m


def run_epoch(model, batches, *, optimizer=None, device='cpu', weights=None,
              expansion_loss='huber', grad_clip_norm=1.0, collect_predictions=False):
    _check_backend()
    training = optimizer is not None
    model.train(training)
    numerators = {k: 0.0 for k in TASKS}
    denominators = {k: 0.0 for k in TASKS}
    predictions = {k: [] for k in TASKS} if collect_predictions else None
    labels = {k: [] for k in TASKS} if collect_predictions else None
    masks = {k: [] for k in TASKS} if collect_predictions else None
    if len(batches) == 0:
        raise ValueError('Empty batch iterator')
    for idx in range(len(batches)):
        x, y, m = _to_torch(batches[idx], device)
        with torch.set_grad_enabled(training):
            out = model(x, training=training)
            total, losses, counts = multitask_loss(y, out, m, weights,
                                                   expansion_loss=expansion_loss)
            if training:
                optimizer.zero_grad(set_to_none=True)
                total.backward()
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
        for task in TASKS:
            count = float(counts[task].detach().cpu())
            numerators[task] += float(losses[task].detach().cpu()) * count
            denominators[task] += count
            if collect_predictions:
                predictions[task].append(out[task].detach().cpu().numpy())
                labels[task].append(y[task].detach().cpu().numpy())
                masks[task].append(m[task].detach().cpu().numpy())
    # Dataset-level masked means, not average of batch means.
    means = {task: numerators[task] / denominators[task] if denominators[task] else 0.0
             for task in TASKS}
    task_weights = weights or {task: 1.0 for task in TASKS}
    result = {'loss': sum(task_weights[k] * means[k] for k in TASKS)}
    result.update({f'{k}_loss': means[k] for k in TASKS})
    result.update({f'{k}_count': denominators[k] for k in TASKS})
    if collect_predictions:
        payload = {'logits': {k: np.concatenate(predictions[k]) for k in TASKS},
                   'labels': {k: np.concatenate(labels[k]) for k in TASKS},
                   'masks': {k: np.concatenate(masks[k]) for k in TASKS}}
        return result, payload
    return result


def predict_test(model, test_batches, *, device='cpu', weights=None, expansion_loss='huber'):
    metrics, raw = run_epoch(model, test_batches, device=device, weights=weights,
                             expansion_loss=expansion_loss, collect_predictions=True)
    probabilities = {}
    for task, logits in raw['logits'].items():
        if task == 'expansion':
            probabilities[task] = logits.reshape(-1)
        elif task in ('question', 'termination'):
            probabilities[task] = (1.0 / (1.0 + np.exp(-np.clip(logits.reshape(-1), -50, 50))))
        else:
            z = logits - np.max(logits, axis=1, keepdims=True)
            exp = np.exp(z)
            probabilities[task] = exp / exp.sum(axis=1, keepdims=True)
    raw['predictions'] = probabilities
    # Report interpretable task metrics on valid labels only.
    for task in TASKS:
        valid = raw['masks'][task].reshape(-1).astype(bool)
        if not valid.any():
            continue
        truth = raw['labels'][task].reshape(-1)[valid]
        if task == 'expansion':
            pred = probabilities[task][valid]
            metrics[f'{task}_mae'] = float(np.mean(np.abs(pred - truth)))
            metrics[f'{task}_rmse'] = float(np.sqrt(np.mean((pred - truth) ** 2)))
        else:
            prob = probabilities[task][valid]
            pred = (prob >= 0.5).astype(int) if task in ('question', 'termination') else prob.argmax(axis=1)
            metrics[f'{task}_accuracy'] = float(np.mean(pred == truth))
            classes = (0, 1) if task in ('question', 'termination') else (0, 1, 2)
            f1s = []
            for cls in classes:
                tp = np.sum((pred == cls) & (truth == cls))
                fp = np.sum((pred == cls) & (truth != cls))
                fn = np.sum((pred != cls) & (truth == cls))
                f1s.append(float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0)
            metrics[f'{task}_macro_f1'] = float(np.mean(f1s))
    return metrics, raw


def fit_predictor(model, train_batches, val_batches, *, epochs=50, lr=3e-4,
                  weight_decay=1e-2, weights=None, expansion_loss='huber',
                  grad_clip_norm=1.0, output_dir='predictor/runs/baseline',
                  patience=8, lr_patience=3, device=None, config=None):
    _check_backend()
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)
    callbacks = TrainingCallbacks(output_dir, patience=patience, lr_patience=lr_patience)

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, train_batches, optimizer=optimizer, device=device,
                                  weights=weights, expansion_loss=expansion_loss,
                                  grad_clip_norm=grad_clip_norm)
        val_metrics = run_epoch(model, val_batches, device=device, weights=weights,
                                expansion_loss=expansion_loss)
        
        for task in ["expansion", "question", "termination", "engagement", "valence"]:
            print(
                task,
                "train:", round(train_metrics[f"{task}_loss"], 4),
                "val:", round(val_metrics[f"{task}_loss"], 4),
            )

        print(f'Epoch {epoch:03d} | train {train_metrics["loss"]:.4f} | '
              f'val {val_metrics["loss"]:.4f} | lr {optimizer.param_groups[0]["lr"]:.2e}')
        print("\n")
        
        stop = callbacks.on_epoch_end(epoch, train_metrics, val_metrics,
                                      model, optimizer, config or {})
        train_batches.on_epoch_end()

        if stop:
            print(f'Early stopping; best epoch {callbacks.best_epoch}')
            break
    callbacks.restore_best(model, device=device)
    return model, callbacks


def save_predictions(path, rows, raw, metrics):
    """Write test outputs without using next_user text as predictor input."""
    from .data import sample_key
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for i, row in enumerate(rows):
            item = {'sample_key': sample_key(row), 'targets': {}}
            for task in TASKS:
                pred = raw['predictions'][task][i]
                item['targets'][task] = {
                    'prediction': float(pred) if np.ndim(pred) == 0 else np.asarray(pred).tolist(),
                    'label': float(np.asarray(raw['labels'][task][i]).reshape(-1)[0]),
                    'mask': bool(raw['masks'][task][i]),
                }
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    with path.with_suffix('.metrics.json').open('w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

"""Framework-light callbacks for the Keras-3 / torch-backend predictor trainer."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import torch


class TrainingCallbacks:
    def __init__(self, output_dir, *, patience=8, min_delta=1e-4,
                 lr_patience=3, lr_factor=0.5, min_lr=1e-6):
        self.directory = Path(output_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.patience = patience
        self.min_delta = min_delta
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.min_lr = min_lr
        self.best = float('inf')
        self.best_epoch = None
        self.wait = 0
        self.lr_wait = 0
        self.history = []
        self.checkpoint = self.directory / 'best_model.pt'

    def on_epoch_end(self, epoch, train_metrics, val_metrics, model, optimizer, config):
        monitor = float(val_metrics['loss'])
        record = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr']}
        record.update({f'train_{k}': float(v) for k, v in train_metrics.items()})
        record.update({f'val_{k}': float(v) for k, v in val_metrics.items()})
        self.history.append(record)
        with (self.directory / 'history.json').open('w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        keys = list(dict.fromkeys(k for r in self.history for k in r))
        with (self.directory / 'history.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.history)
        improved = monitor < self.best - self.min_delta
        if improved:
            self.best, self.best_epoch = monitor, epoch
            self.wait = self.lr_wait = 0
            torch.save({'model_state': model.state_dict(), 'epoch': epoch,
                        'val_loss': monitor, 'config': config}, self.checkpoint)
        else:
            self.wait += 1
            self.lr_wait += 1
            if self.lr_patience and self.lr_wait >= self.lr_patience:
                for group in optimizer.param_groups:
                    group['lr'] = max(self.min_lr, group['lr'] * self.lr_factor)
                self.lr_wait = 0
        return self.wait >= self.patience

    def restore_best(self, model, device='cpu'):
        if not self.checkpoint.exists():
            raise FileNotFoundError(self.checkpoint)
        checkpoint = torch.load(self.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state'])
        return checkpoint

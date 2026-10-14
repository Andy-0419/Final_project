"""EmoWOZ valence classification: partial fine-tuning MiniLM, CE vs weighted CE.

Run from project root:
 python -m dataset.valence.train --data-dir dataset/data/reactions/emowoz --variant both
"""
from __future__ import annotations
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

MODEL_ID = 'sentence-transformers/all-MiniLM-L6-v2'
LABELS = ['negative', 'neutral', 'positive']


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ValenceDataset(Dataset):
    def __init__(self, path: Path):
        self.rows = [json.loads(line) for line in path.open(encoding='utf-8') if line.strip()]
        for row in self.rows:
            if not isinstance(row.get('utterance'), str) or row.get('valence_label') not in (0, 1, 2):
                raise ValueError(f'Invalid training row in {path}: {row}')
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        r = self.rows[index]
        return r['utterance'], int(r['valence_label'])


class Collator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __call__(self, batch):
        texts, labels = zip(*batch)
        encoded = self.tokenizer(list(texts), padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors='pt')
        encoded['labels'] = torch.tensor(labels, dtype=torch.long)
        return encoded


class MiniLMValence(nn.Module):
    def __init__(self, model_id=MODEL_ID, unfrozen_layers=3):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)
        for param in self.encoder.parameters():
            param.requires_grad = False
        layers = self.encoder.encoder.layer
        if not 0 <= unfrozen_layers <= len(layers):
            raise ValueError(f'unfrozen_layers must be in [0, {len(layers)}]')
        for layer in layers[len(layers)-unfrozen_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
        self.classifier = nn.Linear(self.encoder.config.hidden_size, 3)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {'input_ids': input_ids, 'attention_mask': attention_mask}
        if token_type_ids is not None:
            kwargs['token_type_ids'] = token_type_ids
        hidden = self.encoder(**kwargs).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.classifier(pooled)


def evaluate(model, loader, device):
    model.eval()
    gold, pred = [], []
    with torch.inference_mode():
        for batch in loader:
            labels = batch.pop('labels')
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)
            gold.extend(labels.tolist())
            pred.extend(outputs.argmax(-1).cpu().tolist())
    return {
        'accuracy': accuracy_score(gold, pred),
        'macro_f1': f1_score(gold, pred, labels=[0, 1, 2], average='macro', zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(gold, pred),
        'negative_recall': recall_score(gold, pred, labels=[0], average='macro', zero_division=0),
        'confusion_matrix': confusion_matrix(gold, pred, labels=[0, 1, 2]).tolist(),
        'classification_report': classification_report(gold, pred, labels=[0, 1, 2],
                            target_names=LABELS, output_dict=True, zero_division=0),
    }


def train_variant(args, variant, train_ds, dev_loader, test_loader, collator, device):
    seed_all(args.seed)
    model = MiniLMValence(args.model_id, args.unfrozen_layers).to(device)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collator, num_workers=0)
    counts = Counter(row['valence_label'] for row in train_ds.rows)
    if variant == 'weighted' or variant.startswith('partial_'):
        n = len(train_ds)
        alpha = 1.0 if variant == 'weighted' else float(variant.removeprefix('partial_'))
        weights = torch.tensor([(n / (3 * counts[i])) ** alpha for i in range(3)],
                               dtype=torch.float32, device=device)
    else:
        weights = None
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=args.weight_decay)
    output = Path(args.output_dir) / variant
    output.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            labels = batch.pop('labels').to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(**inputs), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(labels)
        dev = evaluate(model, dev_loader, device)
        record = {'epoch': epoch, 'train_loss': total_loss / len(train_ds), 'dev': dev}
        history.append(record)
        print(f'[{variant}] epoch={epoch} loss={record["train_loss"]:.4f} '
              f'dev_macro_f1={dev["macro_f1"]:.4f} neg_recall={dev["negative_recall"]:.4f}', flush=True)
        if dev['macro_f1'] > best_score:
            best_score = dev['macro_f1']
            torch.save({'model_state_dict': model.state_dict(),
                        'model_id': args.model_id, 'unfrozen_layers': args.unfrozen_layers,
                        'max_length': args.max_length, 'label_names': LABELS,
                        'epoch': epoch, 'dev_macro_f1': best_score, 'variant': variant,
                        'class_weights': weights.tolist() if weights is not None else None}, output / 'best.pt')
    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    result = {'variant': variant, 'class_counts': dict(counts), 'class_weights': weights.tolist() if weights is not None else None,
              'weight_alpha': (1.0 if variant == 'weighted' else float(variant.removeprefix('partial_')) if variant.startswith('partial_') else 0.0),
              'best_epoch': checkpoint['epoch'], 'best_dev_macro_f1': best_score,
              'history': history, 'test': evaluate(model, test_loader, device)}
    (output / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'[{variant}] test_macro_f1={result["test"]["macro_f1"]:.4f}')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='dataset/data/reaction/emowoz')
    parser.add_argument('--output-dir', default='/content/drive/MyDrive/Final_project/dataset/data/models/valence')
    parser.add_argument('--model-id', default=MODEL_ID)
    parser.add_argument('--variant', choices=['standard', 'weighted', 'both', 'partial_0.5', 'partial_0.25', 'partials'], default='both')
    parser.add_argument('--unfrozen-layers', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    collator = Collator(tokenizer, args.max_length)
    root = Path(args.data_dir)
    train_ds = ValenceDataset(root / 'emowoz_valence_train.jsonl')
    dev_ds = ValenceDataset(root / 'emowoz_valence_dev.jsonl')
    test_ds = ValenceDataset(root / 'emowoz_valence_test.jsonl')
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, collate_fn=collator)
    variants = (['standard', 'weighted'] if args.variant == 'both' else
                ['partial_0.5', 'partial_0.25'] if args.variant == 'partials' else [args.variant])
    results = {v: train_variant(args, v, train_ds, dev_loader, test_loader, collator, device) for v in variants}
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / ('comparison_partials.json' if args.variant == 'partials' else 'comparison.json')).write_text(json.dumps({k: {'best_dev_macro_f1': v['best_dev_macro_f1'],
                   'test_macro_f1': v['test']['macro_f1']} for k, v in results.items()}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

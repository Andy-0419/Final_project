"""CONVERSE engagement E1/E2: partial MiniLM fine-tuning.

Run from the project root (local or mounted Google Drive):
  python dataset/engagement/train_converse_engagement_finetune.py --unfreeze-layers 1
  python dataset/engagement/train_converse_engagement_finetune.py --unfreeze-layers 2
Or set --project-root /content/drive/MyDrive/Final_project.

Input: dataset/data/reaction/converse/en/repaired/engagement_{train,val,test}.jsonl
Models: dataset/data/models/engagement/
Metrics/predictions: dataset/data/reaction/converse/en/repaired/
"""
from __future__ import annotations
import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd(),
                    help="Root of Final_project; in Colab e.g. /content/drive/MyDrive/Final_project")
    ap.add_argument("--data-dir", type=Path, default=Path('dataset/data/reaction/converse/en/repaired'))
    ap.add_argument("--model-dir", type=Path, default=None, help="Override checkpoint directory")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--unfreeze-layers", type=int, choices=[1, 2], required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--encoder-lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--weight-alpha", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-incomplete-qc", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="Explicitly allow slow CPU training")
    args = ap.parse_args()
    if not 0 <= args.weight_alpha <= 1:
        ap.error("--weight-alpha must be between 0 and 1")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        ap.error("epochs, patience, and batch-size must be positive")

    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    from transformers import AutoModel, AutoTokenizer
    from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report, confusion_matrix

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    project_root = args.project_root.expanduser().resolve()
    root = (args.data_dir if args.data_dir is not None else project_root / "dataset/data/reaction/converse/en/repaired").resolve()
    model_dir = (args.model_dir if args.model_dir is not None else project_root / "dataset/data/models/engagement").resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}. Check --project-root or --data-dir")
    qc_file = root / "qc_summary.json"
    if not args.allow_incomplete_qc:
        if not qc_file.exists() or not json.loads(qc_file.read_text(encoding="utf-8")).get("ready_for_training"):
            raise RuntimeError(f"QC not ready: {qc_file}. Run QC or pass --allow-incomplete-qc deliberately")

    splits = {s: read_jsonl(root / f"engagement_{s}.jsonl") for s in ("train", "val", "test")}
    subjects = {}
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty split: {split}")
        subjects[split] = {str(r["subject_id"]) for r in rows}
        for r in rows:
            if not isinstance(r.get("text_en"), str) or not r["text_en"].strip():
                raise ValueError(f"Empty text_en in {split}: {r.get('sample_id')}")
            if int(r["engagement_label"]) not in (0, 1, 2):
                raise ValueError(f"Invalid label in {split}")
        print(split, len(rows), Counter(int(r["engagement_label"]) for r in rows), "subjects", len(subjects[split]))
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if subjects[a] & subjects[b]:
            raise RuntimeError(f"Subject leakage between {a} and {b}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA not detected. Use Colab GPU or pass --allow-cpu if intentional")
    print("Training device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoder = AutoModel.from_pretrained(args.model)
    layers = encoder.encoder.layer
    if args.unfreeze_layers > len(layers):
        raise ValueError(f"Model has only {len(layers)} transformer layers")
    for p in encoder.parameters():
        p.requires_grad = False
    for layer in layers[-args.unfreeze_layers:]:
        for p in layer.parameters():
            p.requires_grad = True
    # Embeddings and earlier layers remain frozen, but gradients propagate through them to trainable layers.
    hidden_size = encoder.config.hidden_size

    class EngagementModel(nn.Module):
        def __init__(self, enc, dim):
            super().__init__()
            self.encoder = enc
            self.head = nn.Linear(dim, 3)

        def forward(self, **batch):
            output = self.encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return self.head(pooled)

    model = EngagementModel(encoder, hidden_size).to(device)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    print("Trainable encoder params:", sum(p.numel() for p in enc_params),
          "head params:", sum(p.numel() for p in head_params))

    class TextDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, idx):
            r = self.rows[idx]
            return r["text_en"], int(r["engagement_label"])

    def collate(batch):
        texts, labels = zip(*batch)
        tokens = tokenizer(list(texts), padding=True, truncation=True,
                           max_length=args.max_length, return_tensors="pt")
        return tokens, torch.tensor(labels, dtype=torch.long)

    train_loader = DataLoader(TextDataset(splits["train"]), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate)
    eval_loaders = {s: DataLoader(TextDataset(splits[s]), batch_size=args.batch_size,
                                   shuffle=False, collate_fn=collate)
                    for s in ("val", "test")}
    counts = torch.bincount(torch.tensor([int(r["engagement_label"]) for r in splits["train"]]), minlength=3).float()
    if (counts == 0).any():
        raise RuntimeError("Train must contain all three classes")
    balanced = counts.sum() / (3 * counts)
    weights = (1 - args.weight_alpha) + args.weight_alpha * balanced
    print("Class counts:", counts.int().tolist(), "class weights:", [round(v, 4) for v in weights.tolist()])
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": args.encoder_lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        all_true, all_pred = [], []
        for tokens, labels in loader:
            tokens = {k: v.to(device) for k, v in tokens.items()}
            pred = model(**tokens).argmax(dim=-1).cpu().tolist()
            all_pred.extend(pred)
            all_true.extend(labels.tolist())
        metrics = {
            "macro_f1": float(f1_score(all_true, all_pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(all_true, all_pred)),
            "report": classification_report(all_true, all_pred, labels=[0, 1, 2], output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(all_true, all_pred, labels=[0, 1, 2]).tolist(),
        }
        return metrics, all_pred

    tag = f"e{args.unfreeze_layers}_alpha_{str(args.weight_alpha).replace('.', 'p')}_seed_{args.seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt = model_dir / f"engagement_{tag}_best.pt"
    best = -1.0
    best_epoch = 0
    wait = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for tokens, labels in train_loader:
            tokens = {k: v.to(device) for k, v in tokens.items()}
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**tokens)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            batch_n = labels.size(0)
            total_loss += loss.item() * batch_n
            seen += batch_n
        val, _ = evaluate(eval_loaders["val"])
        avg_loss = total_loss / seen
        history.append({"epoch": epoch, "train_loss": avg_loss,
                        "val_macro_f1": val["macro_f1"],
                        "val_balanced_accuracy": val["balanced_accuracy"]})
        print(f"Epoch {epoch}: loss={avg_loss:.4f} val_macro_f1={val['macro_f1']:.4f} val_bal_acc={val['balanced_accuracy']:.4f}", flush=True)
        if val["macro_f1"] > best + 1e-6:
            best = val["macro_f1"]
            best_epoch = epoch
            wait = 0
            torch.save({
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "encoder_name": args.model,
                "unfreeze_layers": args.unfreeze_layers,
                "hidden_size": hidden_size,
                "num_classes": 3,
                "max_length": args.max_length,
                "weight_alpha": args.weight_alpha,
                "class_weights": weights.tolist(),
                "best_epoch": best_epoch,
                "seed": args.seed,
            }, ckpt)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Restore the best checkpoint before any test evaluation.
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    val, _ = evaluate(eval_loaders["val"])
    test, preds = evaluate(eval_loaders["test"])
    majority = Counter(int(r["engagement_label"]) for r in splits["train"]).most_common(1)[0][0]
    majority_f1 = float(f1_score([int(r["engagement_label"]) for r in splits["test"]],
                                 [majority] * len(splits["test"]), average="macro", zero_division=0))
    results = {
        "config": {**vars(args), "project_root": str(project_root), "data_dir": str(root), "model_dir": str(model_dir)},
        "best_epoch": best_epoch,
        "class_counts": counts.int().tolist(),
        "class_weights": weights.tolist(),
        "majority_test_macro_f1": majority_f1,
        "val": val, "test": test, "history": history,
        "checkpoint": str(ckpt),
    }
    metrics_path = root / f"engagement_{tag}_metrics.json"
    predictions_path = root / f"engagement_{tag}_test_predictions.jsonl"
    save_json(metrics_path, results)
    with predictions_path.open("w", encoding="utf-8") as f:
        for row, pred in zip(splits["test"], preds):
            f.write(json.dumps({"sample_id": row["sample_id"], "subject_id": row["subject_id"],
                                "true": int(row["engagement_label"]), "pred": int(pred)}, ensure_ascii=False) + "\n")
    print("Best epoch:", best_epoch, "val macro-F1:", round(val["macro_f1"], 4),
          "test macro-F1:", round(test["macro_f1"], 4),
          "test balanced accuracy:", round(test["balanced_accuracy"], 4),
          "majority baseline:", round(majority_f1, 4))
    print("Test confusion matrix (rows=true, cols=pred):", test["confusion_matrix"])
    print("Saved:", ckpt, metrics_path, predictions_path, sep="\n")


if __name__ == "__main__":
    main()

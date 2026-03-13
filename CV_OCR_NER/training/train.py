"""
train.py  —  Multi-model NER training for CV parsing
Trains bert-base-uncased, roberta-base, and microsoft/deberta-v3-base,
evaluates each by validation entity F1, and saves the best overall model.

Usage:
    python train.py --data dataset.json --epochs 5 --output ./models
"""

import argparse
import json
import os
import random
import shutil

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, RandomSampler
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from utils import (
    ENTITY_LABELS,
    ResumeDataset,
    convert_goldparse,
    idx2tag,
    tag2idx,
    train_and_val_model,
    trim_entity_spans,
)

# ── REPRODUCIBILITY ───────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train BERT-family NER models on CV data")
parser.add_argument("--data",       type=str,   default="dataset.json",
                    help="Path to merged Dataturks JSONL dataset")
parser.add_argument("--epochs",     type=int,   default=5,
                    help="Number of training epochs per model")
parser.add_argument("--output",     type=str,   default="./models",
                    help="Directory to save checkpoints and final model")
parser.add_argument("--max_len",    type=int,   default=500,
                    help="Maximum token sequence length")
parser.add_argument("--val_split",  type=float, default=0.2,
                    help="Fraction of data for validation (default: 0.2)")
parser.add_argument("--warmup_ratio", type=float, default=0.1,
                    help="Fraction of total steps used for LR warmup")
args = parser.parse_args()

os.makedirs(args.output, exist_ok=True)

# ── DEVICE ────────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {DEVICE}", flush=True)
if torch.cuda.is_available():
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}", flush=True)

# ── DATA ──────────────────────────────────────────────────────────────────────
print(f"\n[INFO] Loading dataset from {args.data} ...", flush=True)
data = trim_entity_spans(convert_goldparse(args.data))

if not data:
    raise RuntimeError(f"No data loaded from {args.data}. Check the file path and format.")

# Shuffle before splitting (reproducible)
random.shuffle(data)

n_total = len(data)
n_val   = max(1, int(n_total * args.val_split))
n_train = n_total - n_val

train_data = data[:n_train]
val_data   = data[n_train:]

print(f"[INFO] Total: {n_total} | Train: {n_train} | Val: {n_val}", flush=True)
print(f"[INFO] Entity labels ({len(ENTITY_LABELS)}): {ENTITY_LABELS}", flush=True)

# ── MODEL CONFIGURATIONS ──────────────────────────────────────────────────────
# Each config specifies model ID, batch sizes, and learning rate.
# DeBERTa uses smaller batch + lower LR (larger/more sensitive model).
MODEL_CONFIGS = [
    {
        "name":        "bert-base-uncased",
        "short_name":  "bert",
        "train_batch": 16,
        "val_batch":   32,
        "lr":          3e-5,
    },
    {
        "name":        "roberta-base",
        "short_name":  "roberta",
        "train_batch": 16,
        "val_batch":   32,
        "lr":          2e-5,
    },
    {
        "name":        "microsoft/deberta-v3-base",
        "short_name":  "deberta",
        "train_batch": 8,
        "val_batch":   16,
        "lr":          2e-5,
    },
]

# ── TRAINING LOOP — one pass per model ───────────────────────────────────────
results = {}  # short_name -> {"f1": float, "ckpt": str}

for cfg in MODEL_CONFIGS:
    model_name  = cfg["name"]
    short_name  = cfg["short_name"]

    print(f"\n{'='*64}", flush=True)
    print(f"  MODEL: {model_name}", flush=True)
    print(f"{'='*64}", flush=True)

    # Load tokenizer + model
    print(f"[{short_name}] Loading tokenizer ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"[{short_name}] Loading model ...", flush=True)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(tag2idx),
        ignore_mismatched_sizes=True,
    )
    model.to(DEVICE)

    # Build datasets + dataloaders
    train_dataset = ResumeDataset(train_data, tokenizer, tag2idx, args.max_len)
    val_dataset   = ResumeDataset(val_data,   tokenizer, tag2idx, args.max_len)

    train_loader = DataLoader(
        train_dataset,
        sampler=RandomSampler(train_dataset),
        batch_size=cfg["train_batch"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["val_batch"],
    )

    # Optimizer — AdamW with weight decay on non-bias/norm params
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay)],
            "weight_decay": 0.01,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=cfg["lr"])

    # Linear warmup + linear decay scheduler
    total_steps  = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"[{short_name}] Steps/epoch={len(train_loader)} | "
          f"Total={total_steps} | Warmup={warmup_steps}", flush=True)

    # Train
    best_f1, best_ckpt = train_and_val_model(
        model        = model,
        tokenizer    = tokenizer,
        optimizer    = optimizer,
        scheduler    = scheduler,
        epochs       = args.epochs,
        max_grad_norm= 1.0,
        device       = DEVICE,
        train_dataloader = train_loader,
        valid_dataloader = val_loader,
        output_path  = args.output,
        model_short_name = short_name,
    )

    results[short_name] = {
        "model_name": model_name,
        "val_f1":     best_f1,
        "ckpt":       best_ckpt,
    }
    print(f"[{short_name}] Best val entity F1 = {best_f1:.4f}", flush=True)

    # Free GPU memory before next model
    del model, tokenizer, optimizer, scheduler
    del train_dataset, val_dataset, train_loader, val_loader
    torch.cuda.empty_cache()

# ── COMPARISON TABLE ──────────────────────────────────────────────────────────
print(f"\n{'='*64}", flush=True)
print("  RESULTS COMPARISON", flush=True)
print(f"{'='*64}", flush=True)
print(f"  {'Model':<30} {'Val Entity F1':>14}", flush=True)
print(f"  {'-'*30} {'-'*14}", flush=True)
for short_name, info in results.items():
    print(f"  {info['model_name']:<30} {info['val_f1']:>14.4f}", flush=True)

# ── SELECT AND SAVE BEST MODEL ────────────────────────────────────────────────
best_short = max(results, key=lambda k: results[k]["val_f1"])
best_info  = results[best_short]

best_model_path = os.path.join(args.output, "best_model.bin")
shutil.copy(best_info["ckpt"], best_model_path)

# Save metadata so inference scripts know which model architecture to load
best_meta = {
    "model_name":       best_info["model_name"],
    "short_name":       best_short,
    "val_entity_f1":    best_info["val_f1"],
    "all_results":      {k: {"model_name": v["model_name"], "val_f1": v["val_f1"]}
                         for k, v in results.items()},
    "num_labels":       len(tag2idx),
    "tag2idx":          tag2idx,
}
meta_path = os.path.join(args.output, "best_model_info.json")
with open(meta_path, "w") as f:
    json.dump(best_meta, f, indent=2)

print(f"\n  WINNER: {best_info['model_name']}  (F1={best_info['val_f1']:.4f})", flush=True)
print(f"  Saved best model  → {best_model_path}", flush=True)
print(f"  Saved metadata    → {meta_path}", flush=True)
print(f"{'='*64}", flush=True)

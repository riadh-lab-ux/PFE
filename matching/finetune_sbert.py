"""
matching/finetune_sbert.py  —  Fine-tune all-MiniLM-L6-v2 on resume/job pairs.
Compatible with sentence-transformers >= 3.0
"""

import argparse
import os
from typing import List
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument("--epochs",       type=int,   default=10)
parser.add_argument("--batch_size",   type=int,   default=16)
parser.add_argument("--max_samples",  type=int,   default=None)
parser.add_argument("--output",       type=str,   default="matching/sbert_finetuned")
parser.add_argument("--warmup_ratio", type=float, default=0.1)
args = parser.parse_args()

os.makedirs(args.output, exist_ok=True)

print("[INFO] Loading libraries ...", flush=True)
from datasets import load_dataset, Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import CosineSimilarityLoss
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator

# ── LABEL → SCORE ─────────────────────────────────────────────────────────────
LABEL_TO_SCORE = {
    "Good Fit":      1.0,
    "Fit":           1.0,
    "Potential Fit": 0.5,
    "No Fit":        0.0,
}

def label_to_score(label: str) -> float:
    return LABEL_TO_SCORE.get(label.strip(), 0.0)

# ── LOAD DATASET ──────────────────────────────────────────────────────────────
print("\n[INFO] Loading dataset ...", flush=True)
raw = load_dataset("cnamuangtoun/resume-job-description-fit")

train_raw = raw["train"]
test_raw  = raw["test"]

print(f"[INFO] Train size : {len(train_raw)}", flush=True)
print(f"[INFO] Test size  : {len(test_raw)}",  flush=True)

label_counts = Counter(train_raw["label"])
print(f"[INFO] Label distribution:", flush=True)
for label, count in label_counts.items():
    print(f"         {label:15s} → score {label_to_score(label)} | {count} samples", flush=True)

# ── PREPARE DATASETS ──────────────────────────────────────────────────────────
def prepare_dataset(hf_dataset, max_samples=None):
    """Convert to sentence-transformers format."""
    rows = hf_dataset if max_samples is None else hf_dataset.select(range(min(max_samples, len(hf_dataset))))
    sentence1, sentence2, scores = [], [], []
    for row in rows:
        s1 = row["resume_text"].strip()
        s2 = row["job_description_text"].strip()
        if not s1 or not s2:
            continue
        sentence1.append(s1)
        sentence2.append(s2)
        scores.append(label_to_score(row["label"]))
    return Dataset.from_dict({
        "sentence1": sentence1,
        "sentence2": sentence2,
        "score":     scores,
    })

print(f"\n[INFO] Preparing datasets ...", flush=True)
train_dataset = prepare_dataset(train_raw, max_samples=args.max_samples)
eval_dataset  = prepare_dataset(test_raw)

print(f"[INFO] Train examples : {len(train_dataset)}", flush=True)
print(f"[INFO] Eval  examples : {len(eval_dataset)}",  flush=True)

# ── LOAD MODEL ────────────────────────────────────────────────────────────────
BASE_MODEL = "all-MiniLM-L6-v2"
print(f"\n[INFO] Loading base model: {BASE_MODEL} ...", flush=True)
model = SentenceTransformer(BASE_MODEL)

# ── LOSS ──────────────────────────────────────────────────────────────────────
loss = CosineSimilarityLoss(model)

# ── EVALUATOR ─────────────────────────────────────────────────────────────────
evaluator = EmbeddingSimilarityEvaluator(
    sentences1        = eval_dataset["sentence1"],
    sentences2        = eval_dataset["sentence2"],
    scores            = eval_dataset["score"],
    name              = "cv_job_matching",
    show_progress_bar = True,
)

# ── TRAINING ARGS ─────────────────────────────────────────────────────────────
steps_per_epoch = len(train_dataset) // args.batch_size
total_steps     = steps_per_epoch * args.epochs
warmup_steps    = int(total_steps * args.warmup_ratio)

print(f"\n[INFO] Training config:", flush=True)
print(f"         Epochs       : {args.epochs}",     flush=True)
print(f"         Batch size   : {args.batch_size}", flush=True)
print(f"         Total steps  : {total_steps}",     flush=True)
print(f"         Warmup steps : {warmup_steps}",    flush=True)
print(f"         Output dir   : {args.output}",     flush=True)

training_args = SentenceTransformerTrainingArguments(
    output_dir              = args.output,
    num_train_epochs        = args.epochs,
    per_device_train_batch_size = args.batch_size,
    warmup_steps            = warmup_steps,
    eval_strategy           = "epoch",
    save_strategy           = "epoch",
    load_best_model_at_end  = True,
    metric_for_best_model   = "cv_job_matching_spearman_cosine",
    logging_steps           = steps_per_epoch,
    save_total_limit        = 2,

)

# ── TRAINER ───────────────────────────────────────────────────────────────────
trainer = SentenceTransformerTrainer(
    model       = model,
    args        = training_args,
    train_dataset = train_dataset,
    eval_dataset  = eval_dataset,
    loss        = loss,
    evaluator   = evaluator,
)

print(f"\n[INFO] Starting fine-tuning ...\n", flush=True)
trainer.train()

# ── SAVE BEST MODEL ───────────────────────────────────────────────────────────
model.save(args.output)

# ── FINAL EVALUATION ──────────────────────────────────────────────────────────
print(f"\n[INFO] Final evaluation ...", flush=True)
evaluator(model)

print(f"\n✅ Fine-tuned model saved → {args.output}", flush=True)
print(f"   Update embedder.py: MODEL_NAME = '{args.output}'", flush=True)
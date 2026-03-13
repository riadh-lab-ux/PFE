"""
Training Utilities for CV Resume NER
Works with BERT, RoBERTa, and DeBERTa — all handled generically.
"""

import re
import json
import logging
import numpy as np
from tqdm import trange, tqdm
import torch
from torch.utils.data import Dataset
from sklearn.metrics import classification_report, f1_score

# ── LABEL DEFINITIONS ─────────────────────────────────────────────────────────
tags_vals = [
    "UNKNOWN", "O", "Name", "Degree", "Skills", "College Name",
    "Email Address", "Designation", "Companies worked at",
    "Graduation Year", "Years of Experience", "Location"
]
tag2idx = {t: i for i, t in enumerate(tags_vals)}
idx2tag = {i: t for i, t in enumerate(tags_vals)}

# Labels to EXCLUDE from F1 metric (background / padding labels)
IGNORE_LABELS = {"UNKNOWN", "O"}
ENTITY_LABELS = [t for t in tags_vals if t not in IGNORE_LABELS]

# ── DATA LOADING ──────────────────────────────────────────────────────────────

def convert_goldparse(dataturks_JSON_FilePath):
    """Parse Dataturks JSONL into [(text, {entities: [...]})] format."""
    try:
        training_data = []
        with open(dataturks_JSON_FilePath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            text = data['content'].replace("\n", " ")
            entities = []
            data_annotations = data.get('annotation') or []
            for annotation in data_annotations:
                point = annotation['points'][0]
                labels = annotation['label']
                if not isinstance(labels, list):
                    labels = [labels]
                for label in labels:
                    if label not in tag2idx:
                        continue
                    start = point['start']
                    end   = point['end']
                    txt   = point['text']
                    # Strip surrounding whitespace from span
                    lstrip = len(txt) - len(txt.lstrip())
                    rstrip = len(txt) - len(txt.rstrip())
                    if lstrip:
                        start += lstrip
                    if rstrip:
                        end -= rstrip
                    entities.append((start, end + 1, label))
            training_data.append((text, {"entities": entities}))
        return training_data

    except Exception as e:
        logging.exception(f"Unable to process {dataturks_JSON_FilePath}: {e}")
        return []


def trim_entity_spans(data: list) -> list:
    """Remove leading/trailing whitespace tokens from entity spans."""
    invalid_span_tokens = re.compile(r'\s')
    cleaned_data = []
    for text, annotations in data:
        entities = annotations['entities']
        valid_entities = []
        for start, end, label in entities:
            valid_start = start
            valid_end   = end
            while valid_start < len(text) and invalid_span_tokens.match(text[valid_start]):
                valid_start += 1
            while valid_end > 1 and invalid_span_tokens.match(text[valid_end - 1]):
                valid_end -= 1
            valid_entities.append([valid_start, valid_end, label])
        cleaned_data.append([text, {'entities': valid_entities}])
    return cleaned_data


# ── TOKEN-LEVEL LABEL ASSIGNMENT ──────────────────────────────────────────────

def get_label(offset, labels):
    """Map a (char_start, char_end) token offset to its entity label."""
    if offset[0] == 0 and offset[1] == 0:
        return 'O'
    for label in labels:
        if offset[1] >= label[0] and offset[0] <= label[1]:
            return label[2]
    return 'O'


# ── DATASET ───────────────────────────────────────────────────────────────────

def process_resume(data, tokenizer, tag2idx, max_len, is_test=False):
    """
    Tokenize a single resume and align labels to subword tokens.
    Works for BERT (has token_type_ids), RoBERTa and DeBERTa (no token_type_ids).
    """
    tok = tokenizer(
        data[0],
        max_length=max_len,
        return_offsets_mapping=True,
        padding='max_length',
        truncation=True,
    )

    result = {
        'input_ids':      tok['input_ids'],
        'attention_mask': tok['attention_mask'],
        'labels':         [],
        'orig_labels':    [],
    }

    # Only BERT returns token_type_ids — keep it if present
    if 'token_type_ids' in tok:
        result['token_type_ids'] = tok['token_type_ids']

    if not is_test:
        labels = list(data[1]['entities'])  # copy so reverse is safe
        labels.reverse()
        for off in tok['offset_mapping']:
            label = get_label(off, labels)
            result['orig_labels'].append(label)
            result['labels'].append(tag2idx[label])

    return result


class ResumeDataset(Dataset):
    def __init__(self, resume, tokenizer, tag2idx, max_len, is_test=False):
        self.resume    = resume
        self.tokenizer = tokenizer
        self.tag2idx   = tag2idx
        self.max_len   = max_len
        self.is_test   = is_test

    def __len__(self):
        return len(self.resume)

    def __getitem__(self, idx):
        data = process_resume(
            self.resume[idx], self.tokenizer, self.tag2idx,
            self.max_len, self.is_test
        )
        item = {
            'input_ids':      torch.tensor(data['input_ids'],      dtype=torch.long),
            'attention_mask': torch.tensor(data['attention_mask'], dtype=torch.long),
            'labels':         torch.tensor(data['labels'],         dtype=torch.long),
            'orig_label':     data['orig_labels'],
        }
        # Include token_type_ids only if the tokenizer produced them (BERT only)
        if 'token_type_ids' in data:
            item['token_type_ids'] = torch.tensor(data['token_type_ids'], dtype=torch.long)
        return item


# ── METRICS ───────────────────────────────────────────────────────────────────

def compute_entity_f1(true_ids: list, pred_ids: list) -> float:
    """
    Compute macro-averaged F1 across entity classes (excluding O and UNKNOWN).
    Returns 0.0 if no entity tokens are present.
    """
    entity_idx = [tag2idx[l] for l in ENTITY_LABELS]
    mask = np.isin(true_ids, entity_idx)
    if mask.sum() == 0:
        return 0.0
    return f1_score(
        np.array(true_ids)[mask],
        np.array(pred_ids)[mask],
        labels=entity_idx,
        average='macro',
        zero_division=0,
    )


def print_classification_report(true_ids: list, pred_ids: list):
    """Print per-class P/R/F1 for entity labels."""
    entity_idx    = [tag2idx[l] for l in ENTITY_LABELS]
    target_names  = ENTITY_LABELS
    print(classification_report(
        true_ids, pred_ids,
        labels=entity_idx,
        target_names=target_names,
        zero_division=0,
    ))


# ── TRAINING LOOP ─────────────────────────────────────────────────────────────

def train_and_val_model(
    model,
    tokenizer,
    optimizer,
    scheduler,
    epochs,
    max_grad_norm,
    device,
    train_dataloader,
    valid_dataloader,
    output_path,
    model_short_name,
):
    """
    Train for `epochs` epochs, saving the best checkpoint by validation entity F1.

    Returns
    -------
    best_val_f1 : float
    best_ckpt_path : str   path to the saved best checkpoint
    """
    best_val_f1    = 0.0
    best_ckpt_path = f"{output_path}/best_{model_short_name}.bin"

    pad_id = tokenizer.pad_token_id
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    for epoch in trange(epochs, desc=f"[{model_short_name}] Epoch"):
        # ── TRAIN ──────────────────────────────────────────────────────────
        model.train()
        tr_loss, nb_tr_steps = 0.0, 0
        tr_true, tr_pred     = [], []

        for batch in tqdm(train_dataloader, desc="  Train", leave=False):
            b_ids    = batch['input_ids'].to(device)
            b_mask   = batch['attention_mask'].to(device)
            b_labels = batch['labels'].to(device)

            inputs = dict(
                input_ids      = b_ids,
                attention_mask = b_mask,
                labels         = b_labels,
                return_dict    = True,
            )
            if 'token_type_ids' in batch:
                inputs['token_type_ids'] = batch['token_type_ids'].to(device)

            outputs = model(**inputs)
            loss    = outputs.loss
            logits  = outputs.logits

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            model.zero_grad()

            tr_loss    += loss.item()
            nb_tr_steps += 1

            # Mask out CLS / SEP / PAD tokens for accuracy
            valid_mask = (b_ids != pad_id) & (b_ids != cls_id) & (b_ids != sep_id)
            flat_preds  = torch.argmax(logits, dim=2)[valid_mask].cpu().tolist()
            flat_labels = b_labels[valid_mask].cpu().tolist()
            tr_true.extend(flat_labels)
            tr_pred.extend(flat_preds)

        train_acc = (np.array(tr_true) == np.array(tr_pred)).mean()
        print(f"\n[{model_short_name}] Epoch {epoch+1} | "
              f"Train loss: {tr_loss/nb_tr_steps:.4f} | "
              f"Train acc: {train_acc:.4f}", flush=True)

        # ── VALIDATE ───────────────────────────────────────────────────────
        model.eval()
        val_loss, nb_val_steps = 0.0, 0
        val_true, val_pred     = [], []

        for batch in tqdm(valid_dataloader, desc="  Val", leave=False):
            b_ids    = batch['input_ids'].to(device)
            b_mask   = batch['attention_mask'].to(device)
            b_labels = batch['labels'].to(device)

            inputs = dict(
                input_ids      = b_ids,
                attention_mask = b_mask,
                labels         = b_labels,
                return_dict    = True,
            )
            if 'token_type_ids' in batch:
                inputs['token_type_ids'] = batch['token_type_ids'].to(device)

            with torch.no_grad():
                outputs  = model(**inputs)
                val_loss += outputs.loss.item()
                logits    = outputs.logits

            valid_mask  = (b_ids != pad_id) & (b_ids != cls_id) & (b_ids != sep_id)
            flat_preds   = torch.argmax(logits, dim=2)[valid_mask].cpu().tolist()
            flat_labels  = b_labels[valid_mask].cpu().tolist()
            val_true.extend(flat_labels)
            val_pred.extend(flat_preds)
            nb_val_steps += 1

        val_acc = (np.array(val_true) == np.array(val_pred)).mean()
        val_f1  = compute_entity_f1(val_true, val_pred)

        print(f"[{model_short_name}] Epoch {epoch+1} | "
              f"Val loss: {val_loss/nb_val_steps:.4f} | "
              f"Val acc: {val_acc:.4f} | "
              f"Val entity F1: {val_f1:.4f}", flush=True)

        # Save best checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({"model_state_dict": model.state_dict()}, best_ckpt_path)
            print(f"  ✓ New best F1={val_f1:.4f} — saved to {best_ckpt_path}", flush=True)

    # Print full classification report using best checkpoint
    print(f"\n[{model_short_name}] Final validation classification report:", flush=True)
    print_classification_report(val_true, val_pred)

    return best_val_f1, best_ckpt_path

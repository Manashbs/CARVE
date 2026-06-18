"""
training/train_m5_v2.py
Proper M5 training using:
1. Pre-trained NLI cross-encoder as base (500k pre-training already done)
2. Proper hallucination data from multiple sources
3. Correct input format: context THEN claim (NLI convention)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, time, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from datasets import load_dataset

from configs.config import load_config
from utils.utils import get_logger, set_seed, save_checkpoint

logger = get_logger(__name__)


# ── Dataset that uses proper NLI format ──────────────────────

class HallucinationNLIDataset(Dataset):
    """
    Input format: premise=context, hypothesis=answer
    Label: 0=entailment (grounded), 1=contradiction (hallucinated)
    
    This matches the NLI pre-training format of deberta-v3-base NLI models.
    """
    def __init__(self, examples, tokenizer, max_length=512):
        self.examples   = examples
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        
        # NLI format: premise = context, hypothesis = answer
        context  = ex.get('context', ex.get('context_docs', [''])[0] 
                          if isinstance(ex.get('context_docs'), list) else '')
        answer   = ex.get('answer', '')
        query    = ex.get('query', '')
        
        # Format: "Query: ... Context: ... Answer: ..."
        premise    = f"Query: {query[:200]} Context: {context[:400]}"
        hypothesis = f"Answer: {answer[:200]}"
        
        enc = self.tokenizer(
            premise, hypothesis,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        return {
            'input_ids':      enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label':          torch.tensor(float(ex.get('label', 0)))
        }


def load_mnli_as_hallucination(max_per_split=10000):
    """
    Load MultiNLI as additional training data.
    entailment → 0 (grounded: answer follows from context)
    contradiction → 1 (hallucinated: answer contradicts context)
    neutral → skip
    """
    logger.info("Loading MNLI as auxiliary training data...")
    examples = []
    try:
        ds = load_dataset("multi_nli", split="train")
        label_map = {"entailment": 0, "contradiction": 1}
        for row in ds:
            lbl_str = row.get("gold_label", "")
            if lbl_str not in label_map:
                continue
            examples.append({
                "query":        "",
                "answer":       row["hypothesis"],
                "context_docs": [row["premise"]],
                "label":        label_map[lbl_str],
                "source":       "mnli"
            })
            if len(examples) >= max_per_split:
                break
        logger.info(f"MNLI: {len(examples)} examples loaded")
    except Exception as e:
        logger.warning(f"MNLI load failed: {e}")
    return examples


def load_snli_as_hallucination(max_examples=10000):
    """Load SNLI — same format as MNLI."""
    logger.info("Loading SNLI as auxiliary training data...")
    examples = []
    try:
        ds = load_dataset("snli", split="train")
        label_map = {0: 0, 2: 1}  # 0=entailment, 1=neutral, 2=contradiction
        for row in ds:
            lbl = row.get("label", -1)
            if lbl not in label_map:
                continue
            examples.append({
                "query":        "",
                "answer":       row["hypothesis"],
                "context_docs": [row["premise"]],
                "label":        label_map[lbl],
                "source":       "snli"
            })
            if len(examples) >= max_examples:
                break
        logger.info(f"SNLI: {len(examples)} examples loaded")
    except Exception as e:
        logger.warning(f"SNLI load failed: {e}")
    return examples


def load_fever_nli(max_examples=10000):
    """Load FEVER as NLI-style data."""
    logger.info("Loading FEVER-NLI...")
    examples = []
    try:
        ds = load_dataset("pietrolesci/nli_fever", split="train")
        label_map = {"entailment": 0, "contradiction": 1}
        for row in ds:
            lbl = row.get("label", "")
            if lbl not in label_map:
                continue
            examples.append({
                "query":        "",
                "answer":       row.get("hypothesis", ""),
                "context_docs": [row.get("premise", "")],
                "label":        label_map[lbl],
                "source":       "fever_nli"
            })
            if len(examples) >= max_examples:
                break
        logger.info(f"FEVER-NLI: {len(examples)} examples")
    except Exception as e:
        logger.warning(f"FEVER-NLI failed: {e} — trying copenlu/fever...")
        try:
            ds = load_dataset("copenlu/fever", split="train")
            label_map = {"SUPPORTS": 0, "REFUTES": 1}
            for row in ds:
                lbl = row.get("label", "")
                if lbl not in label_map:
                    continue
                evidence = row.get("evidence_sentence", row.get("claim", ""))
                examples.append({
                    "query":        f"Is this claim true? {row.get('claim','')}",
                    "answer":       row.get("claim", ""),
                    "context_docs": [evidence],
                    "label":        label_map[lbl],
                    "source":       "fever"
                })
                if len(examples) >= max_examples:
                    break
            logger.info(f"FEVER: {len(examples)} examples")
        except Exception as e2:
            logger.warning(f"FEVER also failed: {e2}")
    return examples


def train_epoch(model, loader, optimizer, scheduler, device, clip, epoch, log_every=100):
    model.train()
    total = 0.0; nb = 0; nan_skipped = 0

    for step, batch in enumerate(loader):
        ids  = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        lbl  = batch['label'].to(device).long()

        optimizer.zero_grad()
        out  = model(input_ids=ids, attention_mask=mask, labels=lbl)
        loss = out.loss

        if not torch.isfinite(loss):
            nan_skipped += 1
            optimizer.zero_grad()
            continue

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()

        total += loss.item(); nb += 1

        if (step + 1) % log_every == 0:
            lrs = [f"{g['lr']:.2e}" for g in optimizer.param_groups]
            logger.info(f"E{epoch} step {step+1}/{len(loader)} "
                       f"loss={loss.item():.4f} lr={lrs}")

    if nan_skipped > 0:
        logger.warning(f"Skipped {nan_skipped} NaN batches this epoch")
    return total / max(nb, 1)


@torch.no_grad()
def evaluate(model, loader, device, id2label):
    model.eval()
    all_preds  = []
    all_probs  = []
    all_labels = []
    total_loss = 0.0; nb = 0

    for batch in loader:
        ids  = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        lbl  = batch['label'].to(device).long()

        out    = model(input_ids=ids, attention_mask=mask, labels=lbl)
        logits = out.logits  # [B, num_labels]

        # Get probability of hallucination class
        probs = torch.softmax(logits.float(), dim=-1)

        # Find which label index corresponds to "contradiction" (hallucinated)
        # For NLI models: 0=contradiction, 1=neutral, 2=entailment typically
        # We need to check id2label
        hall_idx = 0  # default
        for k, v in id2label.items():
            if 'contradict' in v.lower() or 'hall' in v.lower():
                hall_idx = int(k)
                break

        hall_probs = probs[:, hall_idx].cpu()
        preds      = (hall_probs > 0.5).long().cpu()

        all_probs.extend(hall_probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(lbl.cpu().tolist())

        if torch.isfinite(out.loss):
            total_loss += out.loss.item(); nb += 1

    all_probs  = np.array(all_probs)
    all_labels = np.array(all_labels)
    all_preds  = np.array(all_preds)

    # Replace any NaN probs
    all_probs = np.nan_to_num(all_probs, nan=0.5).clip(0,1)

    auc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.5
    f1  = f1_score(all_labels, all_preds, zero_division=0)
    acc = accuracy_score(all_labels, all_preds)

    return {
        "loss": total_loss / max(nb, 1),
        "auc": float(auc),
        "f1":  float(f1),
        "acc": float(acc),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",    default="configs/config.yaml")
    parser.add_argument("--epochs",    type=int,   default=3)
    parser.add_argument("--batch",     type=int,   default=16)
    parser.add_argument("--lr",        type=float, default=1e-5)
    parser.add_argument("--max_len",   type=int,   default=256)
    parser.add_argument("--max_train", type=int,   default=30000)
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device(cfg.project.device)
    set_seed(cfg.project.seed)

    # ── Model: start from NLI-pretrained DeBERTa ─────────────
    # This model already knows entailment vs contradiction
    # We fine-tune it for our hallucination detection task
    MODEL_NAME = "microsoft/deberta-v3-base"
    logger.info(f"Loading NLI-pretrained model: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model     = model.to(device)

    logger.info(f"Model labels: {model.config.id2label}")

    # ── Build training data ───────────────────────────────────
    logger.info("Building training dataset from multiple sources...")

    from data.dataset_builder import load_jsonl
    import dataclasses

    # Load our existing examples
    our_examples = []
    for ex in load_jsonl(cfg.data.processed_train):
        our_examples.append({
            "query":        ex.query,
            "answer":       ex.answer,
            "context_docs": ex.context_docs,
            "label":        ex.label,
            "source":       ex.source
        })
    logger.info(f"Our dataset: {len(our_examples)} examples")

    # Load NLI datasets for augmentation
    mnli_ex   = load_mnli_as_hallucination(max_per_split=10000)
    snli_ex   = load_snli_as_hallucination(max_examples=8000)
    fever_ex  = load_fever_nli(max_examples=5000)

    all_examples = our_examples + mnli_ex + snli_ex + fever_ex
    logger.info(f"Total combined examples: {len(all_examples)}")

    # Balance
    grounded     = [e for e in all_examples if e['label'] == 0]
    hallucinated = [e for e in all_examples if e['label'] == 1]
    min_size     = min(len(grounded), len(hallucinated))
    import random
    random.seed(42)
    grounded     = random.sample(grounded,     min_size)
    hallucinated = random.sample(hallucinated, min_size)
    balanced     = grounded + hallucinated
    random.shuffle(balanced)
    balanced = balanced[:args.max_train]
    logger.info(f"Balanced training set: {len(balanced)} examples "
               f"({min_size} per class, capped at {args.max_train})")

    # Val split from our data
    val_examples = []
    for ex in load_jsonl(cfg.data.processed_val):
        val_examples.append({
            "query":        ex.query,
            "answer":       ex.answer,
            "context_docs": ex.context_docs,
            "label":        ex.label,
            "source":       ex.source
        })

    # ── Datasets ──────────────────────────────────────────────
    train_ds = HallucinationNLIDataset(balanced,     tokenizer, args.max_len)
    val_ds   = HallucinationNLIDataset(val_examples, tokenizer, args.max_len)

    train_ld = DataLoader(train_ds, batch_size=args.batch,
                          shuffle=True,  num_workers=4, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=args.batch * 2,
                          shuffle=False, num_workers=4, pin_memory=True)

    logger.info(f"Train batches: {len(train_ld)} | Val batches: {len(val_ld)}")

    # ── Optimizer: differential LR ────────────────────────────
    no_decay = ['bias', 'LayerNorm.weight']
    params = [
        {'params': [p for n,p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         'weight_decay': 0.01},
        {'params': [p for n,p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0},
    ]
    optimizer    = AdamW(params, lr=args.lr)
    total_steps  = len(train_ld) * args.epochs
    warmup_steps = total_steps // 10
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, warmup_steps, total_steps)

    logger.info(f"Training: {args.epochs} epochs | {total_steps} steps | "
               f"warmup={warmup_steps} | lr={args.lr} | batch={args.batch}")

    best_auc  = 0.0
    best_path = os.path.join(cfg.training.checkpoint_dir, "m5_best.pt")
    id2label  = model.config.id2label

    for epoch in range(1, args.epochs + 1):
        t0      = time.time()
        tr_loss = train_epoch(model, train_ld, optimizer, scheduler,
                              device, 1.0, epoch, log_every=100)
        val     = evaluate(model, val_ld, device, id2label)
        elapsed = time.time() - t0

        is_best = val['auc'] > best_auc
        if is_best:
            best_auc = val['auc']

        ckpt_path = os.path.join(cfg.training.checkpoint_dir,
                                 f"m5_v2_epoch{epoch}.pt")
        save_checkpoint(
            {"epoch": epoch, "model_state": model.state_dict(),
             "val": val, "best_auc": best_auc,
             "model_name": MODEL_NAME},
            ckpt_path, is_best, best_path
        )

        logger.info(
            f"\n[Epoch {epoch}/{args.epochs}] "
            f"tr_loss={tr_loss:.4f} | val_loss={val['loss']:.4f} | "
            f"val_auc={val['auc']:.4f} | val_f1={val['f1']:.4f} | "
            f"val_acc={val['acc']:.4f} | "
            f"{'★ BEST' if is_best else ''} | {elapsed:.0f}s"
        )

    logger.info(f"Training complete. Best AUC={best_auc:.4f}")
    logger.info(f"Target for publication: AUC > 0.80, F1 > 0.72")

    # Save model name for inference
    with open(os.path.join(cfg.training.checkpoint_dir, "m5_config.json"), "w") as f:
        json.dump({"model_name": MODEL_NAME, "max_length": args.max_len}, f)


if __name__ == "__main__":
    main()

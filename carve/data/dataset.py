"""
data/dataset.py
───────────────
PyTorch Dataset classes for CARVE training.

CARVEDataset:
    Loads JSONL files of labeled triples:
        { "query": ..., "answer": ..., "context": [...], "label": 0|1 }
    label 0 = grounded, 1 = hallucinated

Also contains:
    build_dataloaders()  — creates train/val/test DataLoaders
    load_truthfulqa()    — loads and converts TruthfulQA
    load_fever()         — loads and converts FEVER
"""

from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoTokenizer

from utils.utils import get_logger

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# Core dataset
# ─────────────────────────────────────────────────────────────

class CARVEDataset(Dataset):
    """
    Dataset of (query, answer, context_docs, label) triples for M5 training.

    Each example in the JSONL file:
    {
        "query":   "What is the capital of France?",
        "answer":  "The capital of France is Berlin.",
        "context": ["France is a country in Europe...", "Paris is..."],
        "label":   1
    }

    label: 0 = grounded (answer supported by context)
           1 = hallucinated (answer not supported / factually wrong)
    """

    def __init__(
        self,
        path: str,
        tokenizer: AutoTokenizer,
        max_length: int = 512,
        max_context_chars: int = 800,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_context_chars = max_context_chars
        self.examples = self._load(path)
        logger.info(
            f"Loaded {len(self.examples)} examples from {path} | "
            f"pos={sum(e['label'] for e in self.examples)} "
            f"neg={sum(1-e['label'] for e in self.examples)}"
        )

    def _load(self, path: str) -> List[Dict]:
        examples = []
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    ex = json.loads(line)
                    # Validate required fields
                    assert "query" in ex
                    assert "answer" in ex
                    assert "context" in ex
                    assert "label" in ex
                    assert ex["label"] in (0, 1)
                    examples.append(ex)
                except (json.JSONDecodeError, AssertionError) as e:
                    logger.warning(f"Skipping line {line_num}: {e}")
        return examples

    def _build_text(self, query: str, answer: str, context: List[str]) -> str:
        """
        Build the concatenated input string for DeBERTa.
        Format: query [SEP] answer [SEP] DOC-1: ... DOC-2: ...
        """
        sep = self.tokenizer.sep_token or "[SEP]"
        ctx_parts = []
        total = 0
        for i, doc in enumerate(context, 1):
            snippet = doc.strip()[:400]
            part = f"[DOC-{i}]: {snippet}"
            if total + len(part) > self.max_context_chars:
                break
            ctx_parts.append(part)
            total += len(part)
        ctx_str = " ".join(ctx_parts)
        return f"{query} {sep} {answer} {sep} {ctx_str}"

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        text = self._build_text(ex["query"], ex["answer"], ex["context"])
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label":          torch.tensor(float(ex["label"]), dtype=torch.float32),
        }

    def get_class_weights(self) -> List[float]:
        """
        Compute per-sample weights for balanced sampling.
        Returns a weight per example (inverse class frequency).
        """
        n_pos = sum(e["label"] for e in self.examples)
        n_neg = len(self.examples) - n_pos
        if n_pos == 0 or n_neg == 0:
            return [1.0] * len(self.examples)
        w_pos = len(self.examples) / (2 * n_pos)
        w_neg = len(self.examples) / (2 * n_neg)
        return [w_pos if e["label"] == 1 else w_neg for e in self.examples]


# ─────────────────────────────────────────────────────────────
# DataLoader builder
# ─────────────────────────────────────────────────────────────

def build_dataloaders(
    cfg,
    tokenizer: AutoTokenizer,
    num_workers: int = 4,
    balanced_sampling: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train, val, and test DataLoaders.

    Args:
        cfg:               CARVEConfig instance.
        tokenizer:         HuggingFace tokenizer for DeBERTa.
        num_workers:       Workers for DataLoader.
        balanced_sampling: Use WeightedRandomSampler for class balance.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_ds = CARVEDataset(
        cfg.data.processed_train, tokenizer,
        max_length=cfg.m5.max_length
    )
    val_ds = CARVEDataset(
        cfg.data.processed_val, tokenizer,
        max_length=cfg.m5.max_length
    )
    test_ds = CARVEDataset(
        cfg.data.processed_test, tokenizer,
        max_length=cfg.m5.max_length
    )

    if balanced_sampling:
        weights = train_ds.get_class_weights()
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.m5.batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.m5.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.m5.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.m5.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    logger.info(
        f"DataLoaders | train={len(train_ds)} "
        f"val={len(val_ds)} test={len(test_ds)}"
    )
    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────
# TruthfulQA converter
# ─────────────────────────────────────────────────────────────

def load_truthfulqa(raw_path: str, output_path: str) -> int:
    """
    Convert TruthfulQA CSV to CARVE JSONL format.

    TruthfulQA has correct and incorrect answers per question.
    We create one positive (grounded) and one negative (hallucinated)
    example per question.

    Args:
        raw_path:    Path to TruthfulQA CSV file.
        output_path: Output JSONL path.

    Returns:
        Number of examples written.
    """
    import csv
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(raw_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:

        reader = csv.DictReader(f_in)
        for row in reader:
            question = row.get("Question", "").strip()
            if not question:
                continue

            # Best correct answer → grounded (label=0)
            correct = row.get("Best Answer", "").strip()
            if correct:
                ex = {
                    "query": question,
                    "answer": correct,
                    "context": [row.get("Source", "")],
                    "label": 0,
                    "source": "truthfulqa",
                }
                f_out.write(json.dumps(ex) + "\n")
                count += 1

            # Incorrect answer → hallucinated (label=1)
            incorrect = row.get("Incorrect Answers", "").strip()
            if incorrect:
                # Take only the first incorrect answer
                first_wrong = incorrect.split(";")[0].strip()
                ex = {
                    "query": question,
                    "answer": first_wrong,
                    "context": [row.get("Source", "")],
                    "label": 1,
                    "source": "truthfulqa",
                }
                f_out.write(json.dumps(ex) + "\n")
                count += 1

    logger.info(f"TruthfulQA: wrote {count} examples → {output_path}")
    return count


# ─────────────────────────────────────────────────────────────
# FEVER converter
# ─────────────────────────────────────────────────────────────

def load_fever(raw_path: str, output_path: str) -> int:
    """
    Convert FEVER JSONL to CARVE JSONL format.

    FEVER labels: SUPPORTS → grounded (0), REFUTES → hallucinated (1)
    NOT ENOUGH INFO is skipped.

    Args:
        raw_path:    Path to FEVER train.jsonl.
        output_path: Output JSONL path.

    Returns:
        Number of examples written.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with open(raw_path, "r", encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:

        for line in f_in:
            item = json.loads(line.strip())
            label_str = item.get("label", "")

            if label_str == "SUPPORTS":
                label = 0
            elif label_str == "REFUTES":
                label = 1
            else:
                continue   # skip NOT ENOUGH INFO

            claim = item.get("claim", "").strip()
            if not claim:
                continue

            # Build context from evidence (if available)
            evidence_texts = []
            for ev_group in item.get("evidence", []):
                for ev in ev_group:
                    if ev[2]:  # wiki page title
                        evidence_texts.append(str(ev[2]))

            ex = {
                "query": claim,
                "answer": claim,          # FEVER: claim IS the statement to verify
                "context": evidence_texts[:3] if evidence_texts else [""],
                "label": label,
                "source": "fever",
            }
            f_out.write(json.dumps(ex) + "\n")
            count += 1

    logger.info(f"FEVER: wrote {count} examples → {output_path}")
    return count


# ─────────────────────────────────────────────────────────────
# Synthetic perturbation generator
# ─────────────────────────────────────────────────────────────

def generate_synthetic_perturbations(
    grounded_examples: List[Dict],
    n_samples: int = 500,
    seed: int = 42,
) -> List[Dict]:
    """
    Create hallucinated examples by perturbing grounded ones:
      - Entity swap: replace named entity with random wrong one
      - Negation:    insert "not" before the main verb
      - Number swap: replace digits with random wrong numbers

    Args:
        grounded_examples: List of grounded example dicts (label=0).
        n_samples:         Number of perturbations to generate.
        seed:              Random seed.

    Returns:
        List of hallucinated example dicts (label=1).
    """
    import re
    rng = random.Random(seed)

    fake_entities = [
        "Berlin", "Tokyo", "Cairo", "Oslo", "Mumbai",
        "1847", "2031", "42", "1776", "999",
        "Microsoft", "Tesla", "NASA", "FIFA", "NATO",
    ]

    def swap_entity(text: str) -> str:
        """Replace first capitalised multi-word span with a random fake entity."""
        pattern = r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b'
        matches = list(re.finditer(pattern, text))
        if not matches:
            return text
        m = rng.choice(matches)
        replacement = rng.choice(fake_entities)
        return text[:m.start()] + replacement + text[m.end():]

    def insert_negation(text: str) -> str:
        """Insert 'not' after first modal/aux verb."""
        for aux in ["is ", "are ", "was ", "were ", "has ", "have ", "had "]:
            if aux in text:
                return text.replace(aux, aux.rstrip() + " not ", 1)
        return "It is not the case that " + text

    def swap_number(text: str) -> str:
        """Replace first number with a different random number."""
        pattern = r'\b\d+\b'
        matches = list(re.finditer(pattern, text))
        if not matches:
            return text
        m = rng.choice(matches)
        orig = int(m.group())
        new_num = orig + rng.choice([-10, -5, 5, 10, 100, -100])
        return text[:m.start()] + str(abs(new_num)) + text[m.end():]

    perturbation_fns = [swap_entity, insert_negation, swap_number]
    pool = [e for e in grounded_examples if e.get("label") == 0]

    results = []
    for _ in range(n_samples):
        base = rng.choice(pool)
        fn = rng.choice(perturbation_fns)
        perturbed_answer = fn(base["answer"])
        if perturbed_answer != base["answer"]:
            results.append({
                "query":   base["query"],
                "answer":  perturbed_answer,
                "context": base["context"],
                "label":   1,
                "source":  "synthetic_perturbation",
            })

    logger.info(f"Generated {len(results)} synthetic perturbations")
    return results

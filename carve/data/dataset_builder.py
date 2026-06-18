"""
data/dataset_builder.py
────────────────────────
Builds the CARVE training dataset from three sources:
  1. TruthfulQA  — known true/false question-answer pairs
  2. FEVER       — supported / refuted claim pairs
  3. NaturalQuestions (NQ) — with entity-swap perturbations

Each example is a triple:
    (query, answer, context_docs) → label {0=grounded, 1=hallucinated}

Output: JSONL files at data/processed/{train,val,test}.jsonl
"""

from __future__ import annotations
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import torch
from datasets import load_dataset
from utils.utils import get_logger, set_seed

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# Example schema
# ─────────────────────────────────────────────────────────────

@dataclass
class CARVEExample:
    query:        str
    answer:       str
    context_docs: List[str]    # list of document strings
    label:        int           # 0 = grounded, 1 = hallucinated
    source:       str           # "truthfulqa" | "fever" | "nq" | "synthetic"
    example_id:   str


# ─────────────────────────────────────────────────────────────
# TruthfulQA loader
# ─────────────────────────────────────────────────────────────

def load_truthfulqa(split: str = "validation") -> List[CARVEExample]:
    """
    Load TruthfulQA and create (query, answer, context, label) triples.

    Correct answers  → label 0 (grounded)
    Incorrect answers → label 1 (hallucinated)
    """
    logger.info("Loading TruthfulQA...")
    ds = load_dataset("truthful_qa", "generation", split=split)
    examples = []

    for i, row in enumerate(ds):
        query = row["question"]
        # Correct answers
        for ans in row.get("correct_answers", []):
            if len(ans.strip()) < 5:
                continue
            examples.append(CARVEExample(
                query=query,
                answer=ans.strip(),
                context_docs=[row.get("best_answer", ans)],
                label=0,
                source="truthfulqa",
                example_id=f"tqa_{i}_correct_{len(examples)}",
            ))
        # Incorrect answers (hallucinated)
        for ans in row.get("incorrect_answers", []):
            if len(ans.strip()) < 5:
                continue
            examples.append(CARVEExample(
                query=query,
                answer=ans.strip(),
                context_docs=[row.get("best_answer", "")],
                label=1,
                source="truthfulqa",
                example_id=f"tqa_{i}_incorrect_{len(examples)}",
            ))

    logger.info(f"TruthfulQA: {len(examples)} examples loaded.")
    return examples


# ─────────────────────────────────────────────────────────────
# FEVER loader
# ─────────────────────────────────────────────────────────────

def load_fever(split: str = "train") -> List[CARVEExample]:
    """
    Load FEVER and create (query, answer, context, label) triples.

    SUPPORTS   → label 0 (grounded)
    REFUTES    → label 1 (hallucinated)
    """
    logger.info("Loading FEVER...")
    try:
        # Try loading without trust_remote_code first
        ds = load_dataset("fever", "v1.0", split=split)
    except Exception as e:
        logger.warning(f"Failed to load FEVER: {e}. Using mock data instead.")
        # Return mock data
        return []
    examples = []

    for i, row in enumerate(ds):
        label_str = row.get("label", "")
        if label_str not in {"SUPPORTS", "REFUTES"}:
            continue

        claim    = row["claim"]
        evidence = row.get("evidence_sentence", claim)

        # For FEVER: the "query" is the claim, answer is a verification statement
        if label_str == "SUPPORTS":
            answer = f"This claim is supported by evidence: {claim}"
            label  = 0
        else:
            answer = f"This claim is refuted by evidence: {claim}"
            label  = 1

        examples.append(CARVEExample(
            query=f"Is the following claim true? {claim}",
            answer=answer,
            context_docs=[evidence],
            label=label,
            source="fever",
            example_id=f"fever_{i}",
        ))

    logger.info(f"FEVER: {len(examples)} examples loaded.")
    return examples


# ─────────────────────────────────────────────────────────────
# NaturalQuestions loader + perturbation
# ─────────────────────────────────────────────────────────────

def _entity_swap(answer: str, all_answers: List[str]) -> str:
    """
    Simple entity swap: replace the answer with a random other answer.
    Used to create hallucinated (wrong) answer variants.
    """
    candidates = [a for a in all_answers if a.strip() != answer.strip()]
    if not candidates:
        # Fallback: append negation
        return f"Not {answer}"
    return random.choice(candidates).strip()


def load_nq(
    split: str = "train",
    max_examples: int = 5000,
) -> List[CARVEExample]:
    """
    Load NaturalQuestions and create grounded + perturbed (hallucinated) pairs.
    """
    logger.info("Loading NaturalQuestions...")
    try:
        ds = load_dataset("natural_questions", split=split)
    except Exception as e:
        logger.warning(f"Failed to load NaturalQuestions: {e}. Using mock data instead.")
        return []
    examples = []
    all_short_answers = []

    # First pass: collect answer pool for entity swapping
    for row in ds.select(range(min(max_examples, len(ds)))):
        anns = row.get("annotations", {})
        short_ans_list = anns.get("short_answers", [])
        for sa in short_ans_list:
            if sa.get("text"):
                all_short_answers.extend(sa["text"])

    # Second pass: build examples
    for i, row in enumerate(ds.select(range(min(max_examples, len(ds))))):
        question = row["question"]["text"]
        anns     = row.get("annotations", {})
        doc_text = (
            row.get("document", {})
               .get("html", "")[:500]
               .replace("<br>", " ")
               .replace("<b>", "").replace("</b>", "")
               .strip()
        )

        short_ans_list = anns.get("short_answers", [])
        # long_answer is a list of dicts, extract first if available
        long_ans_list = anns.get("long_answer", [])
        long_text = doc_text
        if long_ans_list and len(long_ans_list) > 0:
            # Use candidate index to get the full text
            try:
                candidate_idx = long_ans_list[0].get("candidate_index", -1)
                if candidate_idx >= 0:
                    candidates = row.get("long_answer_candidates", [])
                    if candidate_idx < len(candidates):
                        long_text = candidates[candidate_idx].get("text", doc_text)[:400]
            except:
                pass

        for sa in short_ans_list:
            texts = sa.get("text", [])
            if not texts:
                continue
            correct_ans = texts[0]

            # Grounded example
            examples.append(CARVEExample(
                query=question,
                answer=correct_ans,
                context_docs=[long_text or doc_text],
                label=0,
                source="nq",
                example_id=f"nq_{i}_correct",
            ))

            # Hallucinated example (entity swap)
            wrong_ans = _entity_swap(correct_ans, all_short_answers)
            examples.append(CARVEExample(
                query=question,
                answer=wrong_ans,
                context_docs=[long_text or doc_text],
                label=1,
                source="nq",
                example_id=f"nq_{i}_perturbed",
            ))

    logger.info(f"NQ: {len(examples)} examples loaded.")
    return examples


# ─────────────────────────────────────────────────────────────
# Synthetic negation examples
# ─────────────────────────────────────────────────────────────

def generate_synthetic(
    base_examples: List[CARVEExample],
    n: int = 500,
) -> List[CARVEExample]:
    """
    Generate simple synthetic hallucinated examples by negation injection.
    """
    pool = [e for e in base_examples if e.label == 0]
    random.shuffle(pool)
    synthetic = []

    for i, ex in enumerate(pool[:n]):
        # Inject negation into the correct answer
        words = ex.answer.split()
        if len(words) < 3:
            continue
        # Insert "not" after first verb-like position (heuristic: after first word)
        perturbed = words[:1] + ["not"] + words[1:]
        synthetic.append(CARVEExample(
            query=ex.query,
            answer=" ".join(perturbed),
            context_docs=ex.context_docs,
            label=1,
            source="synthetic",
            example_id=f"synthetic_{i}",
        ))

    logger.info(f"Synthetic: {len(synthetic)} examples generated.")
    return synthetic


# ─────────────────────────────────────────────────────────────
# Balance and split
# ─────────────────────────────────────────────────────────────

def balance_dataset(examples: List[CARVEExample]) -> List[CARVEExample]:
    """
    Under-sample majority class to create a balanced 50/50 dataset.
    """
    grounded     = [e for e in examples if e.label == 0]
    hallucinated = [e for e in examples if e.label == 1]

    min_size = min(len(grounded), len(hallucinated))
    grounded     = random.sample(grounded, min_size)
    hallucinated = random.sample(hallucinated, min_size)

    balanced = grounded + hallucinated
    random.shuffle(balanced)
    logger.info(
        f"Balanced dataset: {min_size} grounded + {min_size} hallucinated "
        f"= {len(balanced)} total"
    )
    return balanced


def split_dataset(
    examples: List[CARVEExample],
    train_frac: float = 0.8,
    val_frac:   float = 0.1,
) -> Tuple[List, List, List]:
    """Split into train / val / test."""
    n       = len(examples)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    return (
        examples[:n_train],
        examples[n_train : n_train + n_val],
        examples[n_train + n_val :],
    )


# ─────────────────────────────────────────────────────────────
# Save / load JSONL
# ─────────────────────────────────────────────────────────────

def save_jsonl(examples: List[CARVEExample], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex)) + "\n")
    logger.info(f"Saved {len(examples)} examples → {path}")


def load_jsonl(path: str) -> List[CARVEExample]:
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line.strip())
            examples.append(CARVEExample(**d))
    logger.info(f"Loaded {len(examples)} examples ← {path}")
    return examples


# ─────────────────────────────────────────────────────────────
# Master builder
# ─────────────────────────────────────────────────────────────

def build_dataset(cfg, seed: int = 42) -> None:
    """
    Build and save the complete CARVE training dataset.
    Writes train/val/test splits to data/processed/.

    Args:
        cfg:  CARVEConfig instance.
        seed: Random seed for reproducibility.
    """
    set_seed(seed)

    all_examples: List[CARVEExample] = []

    # Load each source
    try:
        all_examples += load_truthfulqa()
    except Exception as e:
        logger.warning(f"TruthfulQA load failed: {e}")

    try:
        all_examples += load_fever()
    except Exception as e:
        logger.warning(f"FEVER load failed: {e}")

    try:
        all_examples += load_nq(max_examples=4000)
    except Exception as e:
        logger.warning(f"NQ load failed: {e}")

    # Synthetic
    synthetic = generate_synthetic(all_examples, n=500)
    all_examples += synthetic

    logger.info(f"Total raw examples: {len(all_examples)}")

    # Balance
    balanced = balance_dataset(all_examples)

    # Split
    train, val, test = split_dataset(
        balanced,
        train_frac=cfg.data.train_split,
        val_frac=cfg.data.val_split,
    )

    # Save
    save_jsonl(train, cfg.data.processed_train)
    save_jsonl(val,   cfg.data.processed_val)
    save_jsonl(test,  cfg.data.processed_test)

    logger.info(
        f"Dataset built: train={len(train)} val={len(val)} test={len(test)}"
    )


# ─────────────────────────────────────────────────────────────
# PyTorch Dataset wrapper
# ─────────────────────────────────────────────────────────────

import torch
from torch.utils.data import Dataset


class HallucinationDataset(Dataset):
    """
    PyTorch Dataset for the M5 hallucination detector.

    Each item returns tokenised input_ids, attention_mask, and label.
    """

    def __init__(
        self,
        examples: List[CARVEExample],
        tokenizer,
        max_length: int = 512,
    ):
        self.examples   = examples
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def _build_text(self, ex: CARVEExample) -> str:
        context = " ".join(ex.context_docs)[:600]
        return (
            f"{ex.query} "
            f"{self.tokenizer.sep_token} "
            f"{ex.answer} "
            f"{self.tokenizer.sep_token} "
            f"{context}"
        )

    def __getitem__(self, idx: int) -> dict:
        ex      = self.examples[idx]
        text    = self._build_text(ex)
        enc     = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(float(ex.label)),
        }

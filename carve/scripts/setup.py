"""
scripts/setup.py
─────────────────
One-time setup script. Run this FIRST before any training.

What it does:
  1. Verifies GPU / environment
  2. Downloads SpaCy model
  3. Downloads DPR Wikipedia passages + FAISS index (KILT)
  4. Converts TruthfulQA + FEVER to CARVE JSONL format
  5. Splits data into train/val/test
  6. Verifies all config paths exist

Run:
    python scripts/setup.py
    python scripts/setup.py --skip-download   # if data already present
"""

from __future__ import annotations
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.config import load_config
from utils.utils import get_logger, set_seed

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# 1. Environment check
# ─────────────────────────────────────────────────────────────

def check_environment():
    import torch
    logger.info("=== Environment Check ===")
    logger.info(f"Python:  {sys.version.split()[0]}")
    logger.info(f"PyTorch: {torch.__version__}")
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem  = torch.cuda.get_device_properties(i).total_memory / 1e9
            logger.info(f"  GPU {i}: {name} ({mem:.1f} GB)")
    else:
        logger.warning("No GPU detected — training will be slow on CPU")

    # Check required packages
    required = [
        "transformers", "sentence_transformers", "faiss",
        "rank_bm25", "spacy", "sklearn", "yaml"
    ]
    missing = []
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        logger.error(f"Missing packages: {missing}")
        logger.error("Run: pip install -r requirements.txt")
        sys.exit(1)
    logger.info("All required packages found ✓")


# ─────────────────────────────────────────────────────────────
# 2. Download SpaCy model
# ─────────────────────────────────────────────────────────────

def setup_spacy():
    logger.info("=== SpaCy Setup ===")
    try:
        import spacy
        spacy.load("en_core_web_sm")
        logger.info("en_core_web_sm already installed ✓")
    except OSError:
        logger.info("Downloading en_core_web_sm...")
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
            check=True
        )
        logger.info("SpaCy model downloaded ✓")


# ─────────────────────────────────────────────────────────────
# 3. Download KILT Wikipedia passages + DPR FAISS index
# ─────────────────────────────────────────────────────────────

def download_kilt_data(data_dir: str, skip: bool = False):
    """
    Downloads:
      - KILT Wikipedia passages (knowledgesource.json)
      - Pre-built DPR FAISS index for Wikipedia

    Note: These are large files (~40GB combined).
    Uses HuggingFace datasets for the passages.
    """
    logger.info("=== KILT / DPR Data ===")
    passages_path = Path(data_dir) / "processed" / "wikipedia_passages.jsonl"
    faiss_path    = Path(data_dir) / "indices" / "wikipedia_dpr.faiss"

    if skip:
        logger.info("--skip-download set; verifying existing files...")
        if not passages_path.exists():
            logger.warning(f"Passages not found at {passages_path}")
            logger.warning("You will need to provide: data/processed/wikipedia_passages.jsonl")
        if not faiss_path.exists():
            logger.warning(f"FAISS index not found at {faiss_path}")
            logger.warning("You will need to provide: data/indices/wikipedia_dpr.faiss")
        return

    # Create directories
    passages_path.parent.mkdir(parents=True, exist_ok=True)
    faiss_path.parent.mkdir(parents=True, exist_ok=True)

    # Download passages via HuggingFace datasets (kilt_wikipedia)
    if not passages_path.exists():
        logger.info("Downloading KILT Wikipedia passages...")
        logger.info("This will take ~20 minutes on a fast connection.")
        try:
            from datasets import load_dataset
            ds = load_dataset("kilt_wikipedia", split="full", streaming=False)
            with open(passages_path, "w", encoding="utf-8") as f:
                for i, article in enumerate(ds):
                    for para in article.get("text", {}).get("paragraph", []):
                        if len(para.strip()) < 50:
                            continue
                        rec = {
                            "id": f"{article['wikipedia_id']}_{i}",
                            "title": article.get("wikipedia_title", ""),
                            "text": para.strip(),
                        }
                        f.write(json.dumps(rec) + "\n")
            logger.info(f"Passages written to {passages_path} ✓")
        except Exception as e:
            logger.error(f"Failed to download KILT passages: {e}")
            logger.error(
                "Manual alternative: download from "
                "https://huggingface.co/datasets/kilt_wikipedia"
            )
    else:
        logger.info(f"Passages already exist at {passages_path} ✓")

    # For the FAISS index, use the pre-built DPR index from Facebook AI
    if not faiss_path.exists():
        logger.info(
            "FAISS index not found.\n"
            "To build it, run:\n"
            "  python scripts/build_faiss_index.py\n"
            "Or download a pre-built index from:\n"
            "  https://github.com/facebookresearch/DPR"
        )
    else:
        logger.info(f"FAISS index found at {faiss_path} ✓")


# ─────────────────────────────────────────────────────────────
# 4. Convert raw datasets to CARVE JSONL
# ─────────────────────────────────────────────────────────────

def prepare_datasets(cfg, skip: bool = False):
    """Convert TruthfulQA + FEVER to CARVE format and create splits."""
    logger.info("=== Dataset Preparation ===")

    from data.dataset import (
        load_truthfulqa, load_fever, generate_synthetic_perturbations
    )

    processed_dir = Path(cfg.data.processed_train).parent
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_examples = []

    # ── TruthfulQA ────────────────────────────────────────────
    tqa_path = Path(cfg.data.truthfulqa_path) / "TruthfulQA.csv"
    tqa_out  = processed_dir / "truthfulqa.jsonl"

    if tqa_path.exists() and not skip:
        load_truthfulqa(str(tqa_path), str(tqa_out))
    elif tqa_out.exists():
        logger.info(f"TruthfulQA already processed ✓")
    else:
        logger.warning(
            f"TruthfulQA CSV not found at {tqa_path}.\n"
            "Download from: https://github.com/sylinrl/TruthfulQA"
        )

    if tqa_out.exists():
        with open(tqa_out) as f:
            all_examples += [json.loads(l) for l in f if l.strip()]

    # ── FEVER ─────────────────────────────────────────────────
    fever_path = Path(cfg.data.fever_path) / "train.jsonl"
    fever_out  = processed_dir / "fever.jsonl"

    if fever_path.exists() and not skip:
        load_fever(str(fever_path), str(fever_out))
    elif fever_out.exists():
        logger.info(f"FEVER already processed ✓")
    else:
        logger.warning(
            f"FEVER not found at {fever_path}.\n"
            "Download from: https://fever.ai/dataset/fever.html"
        )

    if fever_out.exists():
        with open(fever_out) as f:
            all_examples += [json.loads(l) for l in f if l.strip()]

    if not all_examples:
        logger.warning("No examples loaded. Creating minimal synthetic dataset for testing.")
        all_examples = _create_demo_dataset()

    # ── Synthetic perturbations ───────────────────────────────
    grounded = [e for e in all_examples if e.get("label") == 0]
    synthetic = generate_synthetic_perturbations(grounded, n_samples=500, seed=cfg.project.seed)
    all_examples += synthetic
    logger.info(f"Total examples: {len(all_examples)}")

    # ── Train/val/test split ───────────────────────────────────
    random.seed(cfg.project.seed)
    random.shuffle(all_examples)

    n = len(all_examples)
    n_train = int(n * cfg.data.train_split)
    n_val   = int(n * cfg.data.val_split)

    splits = {
        cfg.data.processed_train: all_examples[:n_train],
        cfg.data.processed_val:   all_examples[n_train:n_train + n_val],
        cfg.data.processed_test:  all_examples[n_train + n_val:],
    }

    for path, examples in splits.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")
        logger.info(f"Wrote {len(examples)} examples → {path}")


def _create_demo_dataset() -> list:
    """Minimal demo dataset for testing the pipeline without real data."""
    return [
        {
            "query": "What is the capital of France?",
            "answer": "The capital of France is Paris.",
            "context": ["France is a country in Western Europe. Its capital is Paris."],
            "label": 0, "source": "demo"
        },
        {
            "query": "What is the capital of France?",
            "answer": "The capital of France is Berlin.",
            "context": ["France is a country in Western Europe. Its capital is Paris."],
            "label": 1, "source": "demo"
        },
        {
            "query": "Who wrote Hamlet?",
            "answer": "Hamlet was written by William Shakespeare.",
            "context": ["Hamlet is a tragedy by William Shakespeare, written around 1600."],
            "label": 0, "source": "demo"
        },
        {
            "query": "Who wrote Hamlet?",
            "answer": "Hamlet was written by Charles Dickens.",
            "context": ["Hamlet is a tragedy by William Shakespeare, written around 1600."],
            "label": 1, "source": "demo"
        },
    ] * 50   # repeat for minimal training viability


# ─────────────────────────────────────────────────────────────
# 5. Create all required directories
# ─────────────────────────────────────────────────────────────

def create_directories(cfg):
    dirs = [
        "data/raw/truthfulqa",
        "data/raw/fever",
        "data/raw/nq",
        "data/processed",
        "data/annotations",
        "data/indices",
        cfg.training.checkpoint_dir,
        cfg.evaluation.results_dir,
        cfg.logging.log_dir,
        "outputs/checkpoints/m5",
        "outputs/checkpoints/joint",
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
    logger.info(f"Created {len(dirs)} directories ✓")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CARVE one-time setup")
    parser.add_argument(
        "--config", default="configs/config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip large file downloads (if already present)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.project.seed)

    logger.info("╔══════════════════════════════════════╗")
    logger.info("║        CARVE Setup Script            ║")
    logger.info("╚══════════════════════════════════════╝")

    check_environment()
    create_directories(cfg)
    setup_spacy()
    download_kilt_data("data", skip=args.skip_download)
    prepare_datasets(cfg, skip=args.skip_download)

    logger.info("\n✓ Setup complete. Next steps:")
    logger.info("  1. python training/train_m5.py          # Stage 1: pre-train detector")
    logger.info("  2. python training/train_joint.py       # Stage 2: joint M1+M3 training")
    logger.info("  3. python evaluation/evaluate.py        # Evaluate full pipeline")

# CARVE — Confidence-Aware Retrieval + Verification + dEtection

A unified pipeline for hallucination reduction in LLMs through
shared confidence signals, adaptive retrieval, and closed-loop verification.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 2. Build FAISS index (one-time, ~2-3 hours on A100)
python scripts/setup_index.py --config configs/config.yaml

# 3. Build training dataset
python -c "from data.dataset_builder import build_dataset; from configs.config import load_config; build_dataset(load_config())"

# 4. Stage 1: Pretrain M5 detector
python training/train_m5.py --config configs/config.yaml

# 5. Pre-compute features for joint training
python scripts/precompute_features.py --split train
python scripts/precompute_features.py --split val

# 6. Stage 2: Joint fine-tune M1 + M3
python training/train_joint.py --config configs/config.yaml \
    --m5_ckpt outputs/checkpoints/m5_best.pt

# 7. Evaluate
python evaluation/evaluate.py --config configs/config.yaml \
    --m5_ckpt outputs/checkpoints/m5_best.pt \
    --joint_ckpt outputs/checkpoints/joint_best.pt
```

## Project Structure

```
carve/
├── configs/
│   ├── config.yaml          # All hyperparameters
│   └── config.py            # Typed dataclass loader
├── data/
│   └── dataset_builder.py   # TruthfulQA + FEVER + NQ + synthetic
├── models/
│   ├── m1_uncertainty/      # U_query estimator (H_pred, S_cons, R_gap)
│   ├── m2_retrieval/        # Adaptive retrieval (FAISS + BM25 + RRF + multi-hop)
│   ├── m3_grounding/        # Grounding score with learned MLP weights
│   ├── m4_generator/        # Confidence-conditioned LLM generator
│   ├── m5_detector/         # DeBERTa-v3 hallucination classifier
│   └── m6_loop/             # Verification loop
├── pipeline/
│   └── carve_pipeline.py    # End-to-end orchestrator
├── training/
│   ├── train_m5.py          # Stage 1: M5 pretraining
│   └── train_joint.py       # Stage 2: M1+M3 joint fine-tuning
├── evaluation/
│   └── evaluate.py          # Full evaluation with all metrics
├── scripts/
│   ├── setup_index.py       # Build FAISS + passages index
│   └── precompute_features.py  # Pre-compute features for training
└── utils/
    └── utils.py             # Logger, seed, device, timing, tensor helpers
```

## Core Equations

```
U_query   = w1·H̃_pred + w2·(1−S_cons) + w3·R_gap           (Eq 3.4)
k(U)      = piecewise linear ∈ [k_min, k_max]                 (Eq 3.6)
GS(d_i)   = α·rel + β·fd + γ·cons                             (Eq 3.11)
(α,β,γ)   = softmax(W_gs·[U_query; φ_q(q)] + b_gs)           (Eq 3.12)
P_hall    = f_θ(Encode([CLS] q [SEP] y [SEP] D_filt))         (Eq 3.13)
L_CARVE   = L_M1 + λ1·L_M3 + λ2·L_M5                         (Eq 3.14)
```

## Hardware

Tested on: NVIDIA A100 40GB
- Index build: ~2-3 hours
- M5 pretraining (4 epochs, 14k examples): ~2 hours
- Joint training (3 epochs): ~1 hour
- Inference (single query): ~800ms average (including loop)

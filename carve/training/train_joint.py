"""
training/train_joint.py
Stage 2: Joint fine-tuning of M1 (UQueryWeights) + M3 (GSWeightMLP).
M5 is frozen. Gradient flows: L_M5 → M3 → M1.
L_CARVE = L_M1 + λ1·L_M3 + λ2·L_M5

Usage: python training/train_joint.py [--config configs/config.yaml] [--m5_ckpt outputs/checkpoints/m5_best.pt]
"""
import argparse, os, time
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from configs.config import load_config
from data.dataset_builder import load_jsonl, CARVEExample
from models.m1_uncertainty.uncertainty_estimator import UQueryWeights
from models.m3_grounding.grounding_score import build_grounding_scorer
from models.m5_detector.hallucination_detector import build_detector
from utils.utils import get_logger, set_seed, save_checkpoint, load_checkpoint

logger = get_logger(__name__)


# ── Pre-computed features dataset ──────────────────────────────
class PrecomputedFeaturesDataset(Dataset):
    """
    Loads pre-computed (H_pred, S_cons, R_gap, q_embed, rel, fd, cons, label)
    so training doesn't require LLM forward passes per step.
    Features must be pre-extracted via scripts/precompute_features.py
    """
    def __init__(self, path: str):
        import json
        self.data = []
        with open(path) as f:
            for line in f:
                self.data.append(json.loads(line))
        logger.info(f"Loaded {len(self.data)} pre-computed feature rows from {path}")

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        return {
            "h_pred":   torch.tensor(d["h_pred"],   dtype=torch.float32),
            "s_cons":   torch.tensor(d["s_cons"],   dtype=torch.float32),
            "r_gap":    torch.tensor(d["r_gap"],    dtype=torch.float32),
            "q_embed":  torch.tensor(d["q_embed"],  dtype=torch.float32),   # [d_q]
            "rel":      torch.tensor(d["rel"],      dtype=torch.float32),   # [N_docs]
            "fd":       torch.tensor(d["fd"],       dtype=torch.float32),
            "cons":     torch.tensor(d["cons"],     dtype=torch.float32),
            "label":    torch.tensor(d["label"],    dtype=torch.float32),
            "p_hall_m5":torch.tensor(d["p_hall_m5"],dtype=torch.float32),  # frozen M5 prediction
        }


def train_joint(cfg, device, m5_ckpt_path=None):
    set_seed(cfg.project.seed)

    features_train = os.path.join("data/processed", "features_train.jsonl")
    features_val   = os.path.join("data/processed", "features_val.jsonl")

    if not os.path.exists(features_train):
        logger.error(
            f"Pre-computed features not found at {features_train}.\n"
            f"Run: python scripts/precompute_features.py first.")
        return

    train_ds = PrecomputedFeaturesDataset(features_train)
    val_ds   = PrecomputedFeaturesDataset(features_val)
    train_ld = DataLoader(train_ds, batch_size=cfg.training.batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=cfg.training.batch_size*2, shuffle=False, num_workers=4, pin_memory=True)

    # ── Build trainable modules ─────────────────────────────
    w_module  = UQueryWeights(cfg.m1.w_init).to(device)   # M1 weights only
    gs_scorer = build_grounding_scorer(cfg, device)        # M3 MLP

    # ── Load frozen M5 ─────────────────────────────────────
    detector = build_detector(cfg, device)
    if m5_ckpt_path and os.path.exists(m5_ckpt_path):
        ckpt = load_checkpoint(m5_ckpt_path, device)
        detector.load_state_dict(ckpt["model_state"])
        logger.info(f"Loaded M5 from {m5_ckpt_path}")
    for p in detector.parameters(): p.requires_grad_(False)
    detector.eval()

    # ── Optimiser ───────────────────────────────────────────
    params = list(w_module.parameters()) + list(gs_scorer.weight_mlp.parameters())
    optimizer   = AdamW(params, lr=cfg.training.learning_rate_m1, weight_decay=1e-4)
    total_steps = len(train_ld) * cfg.training.num_epochs_joint
    scheduler   = OneCycleLR(optimizer, max_lr=cfg.training.learning_rate_m1,
                              total_steps=total_steps, pct_start=cfg.training.warmup_steps/total_steps)
    scaler      = torch.cuda.amp.GradScaler() if cfg.project.mixed_precision else None
    bce         = nn.BCELoss()
    best_loss   = float("inf")
    best_path   = os.path.join(cfg.training.checkpoint_dir, "joint_best.pt")

    logger.info(f"Starting joint training: {cfg.training.num_epochs_joint} epochs, trainable params="
                f"{sum(p.numel() for p in params):,}")

    for epoch in range(1, cfg.training.num_epochs_joint + 1):
        w_module.train(); gs_scorer.weight_mlp.train()
        ep_loss = 0.0; nb = 0; t0 = time.time()

        for step, batch in enumerate(train_ld):
            h      = batch["h_pred"].to(device)
            s      = batch["s_cons"].to(device)
            r      = batch["r_gap"].to(device)
            q_emb  = batch["q_embed"].to(device)           # [B, d_q]
            rel_s  = batch["rel"].to(device)               # [B, N]
            fd_s   = batch["fd"].to(device)
            cons_s = batch["cons"].to(device)
            lbl    = batch["label"].to(device)             # [B]
            p_m5   = batch["p_hall_m5"].to(device)         # frozen M5 signal [B]

            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=scaler is not None):
                # M1: compute U_query
                u_query = w_module(h, 1.0 - s, r)                       # [B]

                # M3: compute mean GS per example (used as a grounding proxy)
                gs_mat  = gs_scorer.forward_for_training(q_emb, u_query.detach(), rel_s, fd_s, cons_s)  # [B,N]
                gs_mean = gs_mat.mean(dim=1)                             # [B]

                # Losses
                # L_M1: U_query should correlate with hallucination label
                L_m1 = bce(u_query.clamp(1e-6, 1-1e-6), lbl)

                # L_M3: mean GS should be low when hallucinated (low grounding)
                L_m3 = bce(gs_mean.clamp(1e-6, 1-1e-6), 1.0 - lbl)

                # L_M5: use frozen M5's predictions as additional supervision
                L_m5 = bce(u_query.clamp(1e-6, 1-1e-6), p_m5.clamp(1e-6, 1-1e-6))

                loss = L_m1 + cfg.training.lambda1 * L_m3 + cfg.training.lambda2 * L_m5

            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, cfg.training.gradient_clip)
                scaler.step(optimizer); scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(params, cfg.training.gradient_clip)
                optimizer.step()

            scheduler.step(); ep_loss += loss.item(); nb += 1

            if (step+1) % cfg.logging.log_every_n_steps == 0:
                w = w_module.weights.tolist()
                logger.info(f"Epoch {epoch} step {step+1}/{len(train_ld)} "
                            f"loss={loss.item():.4f} L_m1={L_m1.item():.4f} "
                            f"L_m3={L_m3.item():.4f} L_m5={L_m5.item():.4f} "
                            f"w=[{w[0]:.3f},{w[1]:.3f},{w[2]:.3f}]")

        # ── Validation ─────────────────────────────────────
        w_module.eval(); gs_scorer.weight_mlp.eval()
        val_loss = 0.0; vnb = 0
        with torch.no_grad():
            for batch in val_ld:
                h=batch["h_pred"].to(device); s=batch["s_cons"].to(device)
                r=batch["r_gap"].to(device); q_emb=batch["q_embed"].to(device)
                rel_s=batch["rel"].to(device); fd_s=batch["fd"].to(device)
                cons_s=batch["cons"].to(device); lbl=batch["label"].to(device)
                p_m5=batch["p_hall_m5"].to(device)
                u = w_module(h, 1.0-s, r)
                gs_mat = gs_scorer.forward_for_training(q_emb, u.detach(), rel_s, fd_s, cons_s)
                gs_mean = gs_mat.mean(1)
                vl = (bce(u.clamp(1e-6,1-1e-6), lbl)
                      + cfg.training.lambda1 * bce(gs_mean.clamp(1e-6,1-1e-6), 1.0-lbl)
                      + cfg.training.lambda2 * bce(u.clamp(1e-6,1-1e-6), p_m5.clamp(1e-6,1-1e-6)))
                val_loss += vl.item(); vnb += 1
        val_loss /= max(vnb, 1)

        is_best = val_loss < best_loss
        if is_best: best_loss = val_loss

        w_final = w_module.weights.tolist()
        ckpt = os.path.join(cfg.training.checkpoint_dir, f"joint_epoch{epoch}.pt")
        save_checkpoint({
            "epoch": epoch,
            "w_module_state":  w_module.state_dict(),
            "gs_mlp_state":    gs_scorer.weight_mlp.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": val_loss, "weights": w_final,
        }, ckpt, is_best, best_path)

        logger.info(f"[Epoch {epoch}/{cfg.training.num_epochs_joint}] "
                    f"train_loss={ep_loss/max(nb,1):.4f} val_loss={val_loss:.4f} "
                    f"weights=[{w_final[0]:.3f},{w_final[1]:.3f},{w_final[2]:.3f}] "
                    f"{'★ BEST' if is_best else ''} {time.time()-t0:.0f}s")

    logger.info(f"Joint training done. Best val_loss={best_loss:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="configs/config.yaml")
    parser.add_argument("--m5_ckpt", default="outputs/checkpoints/m5_best.pt")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = torch.device(cfg.project.device)
    train_joint(cfg, device, args.m5_ckpt)


if __name__ == "__main__":
    main()

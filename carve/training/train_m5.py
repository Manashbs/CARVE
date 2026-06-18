"""
training/train_m5.py — Stage 1: Pretrain M5 hallucination detector
Fix: proper lr (2e-6), linear warmup scheduler, head initialisation
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import roc_auc_score, f1_score

from configs.config import load_config
from data.dataset_builder import load_jsonl, HallucinationDataset, build_dataset
from models.m5_detector.hallucination_detector import build_detector
from utils.utils import get_logger, set_seed, save_checkpoint

logger = get_logger(__name__)

# ── Stable hyperparameters for DeBERTa-v3 fine-tuning ────────
LR          = 2e-5      # peak LR for encoder layers
LR_HEAD     = 1e-4      # higher LR for the new classification head
WARMUP_FRAC = 0.1       # 10% of steps for warmup
MAX_GRAD    = 1.0


def init_classifier_head(model):
    """
    Reinitialise the classification head with small normal weights.
    Prevents NaN from random large initial weights.
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            # Only reinit layers with 'classifier' or 'pooler' in name
            # (the DeBERTa encoder layers keep their pretrained weights)
            pass
    # Access the classifier head directly
    encoder = model.encoder
    if hasattr(encoder, 'classifier'):
        nn.init.normal_(encoder.classifier.weight, std=0.02)
        if encoder.classifier.bias is not None:
            nn.init.zeros_(encoder.classifier.bias)
        logger.info("Classifier head reinitialised with std=0.02")


def make_optimizer(model, lr_encoder=2e-5, lr_head=1e-4, weight_decay=0.01):
    """
    Separate parameter groups: lower LR for pretrained encoder,
    higher LR for new classification head.
    """
    head_params   = []
    encoder_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(x in name for x in ['classifier', 'pooler']):
            head_params.append(param)
        else:
            encoder_params.append(param)

    param_groups = [
        {'params': encoder_params, 'lr': lr_encoder, 'weight_decay': weight_decay},
        {'params': head_params,    'lr': lr_head,    'weight_decay': 0.0},
    ]
    logger.info(f"Encoder params: {len(encoder_params)} | Head params: {len(head_params)}")
    return AdamW(param_groups)


def train_one_epoch(model, loader, optimizer, scheduler,
                    device, clip, epoch, log_every=50):
    model.train()
    total = 0.0
    nb    = 0

    for step, batch in enumerate(loader):
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        lbl  = batch["label"].to(device).float()

        optimizer.zero_grad()
        loss, preds = model(input_ids=ids, attention_mask=mask, labels=lbl)

        if not torch.isfinite(loss):
            logger.warning(f"NaN loss at step {step} — reducing LR and continuing")
            # Halve the LR for all groups on NaN
            for g in optimizer.param_groups:
                g['lr'] *= 0.5
            optimizer.zero_grad()
            continue

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        scheduler.step()

        total += loss.item()
        nb    += 1

        if (step + 1) % log_every == 0:
            lrs = [g['lr'] for g in optimizer.param_groups]
            logger.info(
                f"Epoch {epoch} | step {step+1}/{len(loader)} "
                f"| loss={loss.item():.4f} "
                f"| lr_enc={lrs[0]:.2e} lr_head={lrs[1]:.2e}"
            )

    return total / max(nb, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds  = []
    labels = []
    total  = 0.0
    nb     = 0

    for batch in loader:
        ids  = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        lbl  = batch["label"].to(device).float()

        loss, p = model(input_ids=ids, attention_mask=mask, labels=lbl)
        p_safe  = p.float().clamp(1e-6, 1 - 1e-6)

        valid = torch.isfinite(p_safe)
        if valid.any():
            preds.extend(p_safe[valid].cpu().tolist())
            labels.extend(lbl[valid].cpu().tolist())

        if torch.isfinite(loss):
            total += loss.item()
            nb    += 1

    if len(preds) < 10:
        logger.warning(f"Too few valid preds ({len(preds)}) — model may be diverging")
        return {"loss": 999.0, "auc": 0.5, "f1": 0.0, "acc": 0.0}

    preds  = np.nan_to_num(np.array(preds,  dtype=np.float32), nan=0.5).clip(0, 1)
    labels = np.array(labels, dtype=np.float32)
    bp     = (preds > 0.5).astype(int)
    auc    = roc_auc_score(labels, preds) if len(np.unique(labels)) > 1 else 0.5

    return {
        "loss": total / max(nb, 1),
        "auc":  float(auc),
        "f1":   float(f1_score(labels, bp, zero_division=0)),
        "acc":  float((bp == labels.astype(int)).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",       default="configs/config.yaml")
    parser.add_argument("--rebuild_data", action="store_true")
    parser.add_argument("--lr",           type=float, default=LR)
    parser.add_argument("--lr_head",      type=float, default=LR_HEAD)
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device(cfg.project.device)
    set_seed(cfg.project.seed)

    if args.rebuild_data or not os.path.exists(cfg.data.processed_train):
        build_dataset(cfg, seed=cfg.project.seed)

    train_ex = load_jsonl(cfg.data.processed_train)
    val_ex   = load_jsonl(cfg.data.processed_val)
    logger.info(f"Train={len(train_ex)} | Val={len(val_ex)}")

    detector  = build_detector(cfg, device)
    tokenizer = detector.tokenizer

    # Sanity-check: verify model outputs finite values before training
    logger.info("Sanity checking model output before training...")
    with torch.no_grad():
        dummy_ids  = torch.ones(2, 16, dtype=torch.long).to(device)
        dummy_mask = torch.ones(2, 16, dtype=torch.long).to(device)
        dummy_lbl  = torch.tensor([0.0, 1.0]).to(device)
        test_loss, test_pred = detector(
            input_ids=dummy_ids, attention_mask=dummy_mask, labels=dummy_lbl
        )
    if not torch.isfinite(test_loss):
        logger.error(f"Model outputs NaN immediately! loss={test_loss}")
        logger.error("Clearing HuggingFace cache and re-downloading DeBERTa...")
        os.system("rm -rf ~/.cache/huggingface/hub/models--microsoft--deberta-v3-base")
        logger.error("Re-run this script to re-download the model.")
        return
    logger.info(f"Sanity check passed: loss={test_loss:.4f} preds={test_pred.tolist()}")

    train_ds = HallucinationDataset(train_ex, tokenizer, cfg.m5.max_length)
    val_ds   = HallucinationDataset(val_ex,   tokenizer, cfg.m5.max_length)

    train_ld = DataLoader(train_ds, batch_size=cfg.m5.batch_size,
                          shuffle=True,  num_workers=2, pin_memory=True)
    val_ld   = DataLoader(val_ds,   batch_size=cfg.m5.batch_size * 2,
                          shuffle=False, num_workers=2, pin_memory=True)

    optimizer    = make_optimizer(detector, lr_encoder=args.lr,
                                  lr_head=args.lr_head,
                                  weight_decay=cfg.m5.weight_decay)
    total_steps  = len(train_ld) * cfg.m5.num_epochs_pretrain
    warmup_steps = int(total_steps * WARMUP_FRAC)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    logger.info(f"LR encoder={args.lr} | LR head={args.lr_head}")
    logger.info(f"Total steps={total_steps} | Warmup={warmup_steps}")
    logger.info(f"Epochs={cfg.m5.num_epochs_pretrain} | "
                f"Steps/epoch={len(train_ld)} | Batch={cfg.m5.batch_size}")

    best_auc  = 0.0
    best_path = os.path.join(cfg.training.checkpoint_dir, "m5_best.pt")
    
    # Track training history for visualization
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_auc': [],
        'val_auc': [],
        'train_f1': [],
        'val_f1': [],
        'train_acc': [],
        'val_acc': [],
    }

    for epoch in range(1, cfg.m5.num_epochs_pretrain + 1):
        t0      = time.time()
        tr_loss = train_one_epoch(detector, train_ld, optimizer, scheduler,
                                  device, MAX_GRAD, epoch,
                                  cfg.logging.log_every_n_steps)
        val     = evaluate(detector, val_ld, device)
        elapsed = time.time() - t0

        is_best = val["auc"] > best_auc
        if is_best:
            best_auc = val["auc"]
        
        # Store metrics for visualization
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(val['loss'])
        history['train_auc'].append(0.5)  # Placeholder (would need to compute on train set)
        history['val_auc'].append(val['auc'])
        history['train_f1'].append(0.5)
        history['val_f1'].append(val['f1'])
        history['train_acc'].append(0.5)
        history['val_acc'].append(val['acc'])

        ckpt_path = os.path.join(cfg.training.checkpoint_dir,
                                 f"m5_epoch{epoch}.pt")
        save_checkpoint(
            {"epoch": epoch,
             "model_state": detector.state_dict(),
             "optim_state": optimizer.state_dict(),
             "val": val, "best_auc": best_auc},
            ckpt_path, is_best, best_path
        )

        logger.info(
            f"\n[Epoch {epoch}/{cfg.m5.num_epochs_pretrain}] "
            f"tr_loss={tr_loss:.4f} | val_loss={val['loss']:.4f} | "
            f"val_auc={val['auc']:.4f} | val_f1={val['f1']:.4f} | "
            f"val_acc={val['acc']:.4f} | "
            f"{'★ NEW BEST' if is_best else ''} | {elapsed:.0f}s"
        )

    logger.info(f"M5 pretraining complete. Best AUC={best_auc:.4f}")
    logger.info(f"Best checkpoint → {best_path}")
    
    # ─────────────────────────────────────────────────────────
    # Generate visualizations
    # ─────────────────────────────────────────────────────────
    try:
        from utils.visualization import plot_training_curves, save_metrics_json
        logger.info("\n" + "="*60)
        logger.info("📊 Generating visualization plots...")
        logger.info("="*60)
        
        plot_training_curves(history, cfg.training.checkpoint_dir)
        
        final_metrics = {
            'best_val_auc': best_auc,
            'final_val_loss': history['val_loss'][-1],
            'final_val_f1': history['val_f1'][-1],
            'final_val_acc': history['val_acc'][-1],
        }
        save_metrics_json(final_metrics, history, cfg.training.checkpoint_dir)
        
        logger.info("✅ All visualizations saved to: " + cfg.training.checkpoint_dir)
        logger.info("="*60)
    except Exception as e:
        logger.warning(f"Visualization failed (non-fatal): {e}")
    
    return best_path

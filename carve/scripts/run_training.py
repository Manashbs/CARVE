#!/usr/bin/env python
"""
scripts/run_training.py
Comprehensive training script for CARVE with full visualization and reporting.

Usage:
    cd carve
    python scripts/run_training.py                  # Run with default config
    python scripts/run_training.py --stage m5       # Train only M5
    python scripts/run_training.py --stage joint    # Train only joint
    python scripts/run_training.py --rebuild        # Rebuild dataset first

Output:
    - Trained models saved to outputs/checkpoints/
    - Metrics and plots saved to outputs/results/
    - Logs saved to outputs/logs/
"""
import argparse
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import load_config
from data.dataset_builder import load_jsonl, HallucinationDataset, build_dataset
from models.m5_detector.hallucination_detector import build_detector
from training.train_m5 import train_one_epoch, evaluate, make_optimizer, init_classifier_head, LR, LR_HEAD, WARMUP_FRAC, MAX_GRAD
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from utils.utils import get_logger, set_seed, save_checkpoint, load_checkpoint
from utils.visualization import (
    plot_training_curves, plot_roc_curve, plot_confusion_matrix,
    plot_prediction_distribution, plot_calibration_curve, plot_metrics_summary,
    save_metrics_json, create_research_summary_figure
)

logger = get_logger(__name__)


def train_m5_stage(cfg, device):
    """Stage 1: Train M5 hallucination detector."""
    logger.info("\n" + "="*70)
    logger.info("🚀 STAGE 1: M5 HALLUCINATION DETECTOR - PRETRAINING")
    logger.info("="*70)
    
    set_seed(cfg.project.seed)
    
    # Load data
    logger.info("📂 Loading dataset...")
    if not os.path.exists(cfg.data.processed_train):
        logger.warning("Dataset not found. Building...")
        build_dataset(cfg, seed=cfg.project.seed)
    
    train_ex = load_jsonl(cfg.data.processed_train)
    val_ex = load_jsonl(cfg.data.processed_val)
    logger.info(f"✅ Train={len(train_ex)} | Val={len(val_ex)}")
    
    # Build model
    logger.info("🧠 Building detector model...")
    detector = build_detector(cfg, device)
    tokenizer = detector.tokenizer
    logger.info(f"✅ Model: {cfg.m5.model_name}")
    
    # Create datasets and dataloaders
    logger.info("📦 Creating datasets...")
    train_ds = HallucinationDataset(train_ex, tokenizer, cfg.m5.max_length)
    val_ds = HallucinationDataset(val_ex, tokenizer, cfg.m5.max_length)
    
    train_ld = DataLoader(train_ds, batch_size=cfg.m5.batch_size,
                          shuffle=True, num_workers=2, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=cfg.m5.batch_size * 2,
                        shuffle=False, num_workers=2, pin_memory=True)
    logger.info(f"✅ DataLoaders created | Batch size: {cfg.m5.batch_size}")
    
    # Setup training
    logger.info("⚙️ Setting up training...")
    optimizer = make_optimizer(detector, lr_encoder=LR, lr_head=LR_HEAD,
                               weight_decay=cfg.m5.weight_decay)
    total_steps = len(train_ld) * cfg.m5.num_epochs_pretrain
    warmup_steps = int(total_steps * WARMUP_FRAC)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
    )
    
    logger.info(f"✅ Optimizer: AdamW | LR encoder={LR} | LR head={LR_HEAD}")
    logger.info(f"✅ Total steps={total_steps} | Warmup={warmup_steps}")
    logger.info(f"✅ Epochs={cfg.m5.num_epochs_pretrain} | Steps/epoch={len(train_ld)}")
    
    # Training loop
    best_auc = 0.0
    best_path = os.path.join(cfg.training.checkpoint_dir, "m5_best.pt")
    history = {
        'train_loss': [], 'val_loss': [],
        'train_auc': [], 'val_auc': [],
        'train_f1': [], 'val_f1': [],
        'train_acc': [], 'val_acc': [],
    }
    
    logger.info("\n" + "="*70)
    logger.info("▶️  STARTING TRAINING LOOP")
    logger.info("="*70)
    
    for epoch in range(1, cfg.m5.num_epochs_pretrain + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(detector, train_ld, optimizer, scheduler,
                                  device, MAX_GRAD, epoch, cfg.logging.log_every_n_steps)
        val = evaluate(detector, val_ld, device)
        elapsed = time.time() - t0
        
        is_best = val["auc"] > best_auc
        if is_best:
            best_auc = val["auc"]
        
        # Store metrics
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(val['loss'])
        history['val_auc'].append(val['auc'])
        history['val_f1'].append(val['f1'])
        history['val_acc'].append(val['acc'])
        
        # Save checkpoint
        ckpt_path = os.path.join(cfg.training.checkpoint_dir, f"m5_epoch{epoch}.pt")
        save_checkpoint(
            {"epoch": epoch, "model_state": detector.state_dict(),
             "optim_state": optimizer.state_dict(), "val": val, "best_auc": best_auc},
            ckpt_path, is_best, best_path
        )
        
        status = "★ NEW BEST" if is_best else ""
        logger.info(
            f"\n📊 [Epoch {epoch}/{cfg.m5.num_epochs_pretrain}] "
            f"train_loss={tr_loss:.4f} | val_loss={val['loss']:.4f} | "
            f"val_auc={val['auc']:.4f} | val_f1={val['f1']:.4f} | "
            f"val_acc={val['acc']:.4f} {status} | {elapsed:.0f}s"
        )
    
    logger.info("\n" + "="*70)
    logger.info(f"✅ M5 PRETRAINING COMPLETE")
    logger.info(f"   Best AUC: {best_auc:.4f}")
    logger.info(f"   Best checkpoint: {best_path}")
    logger.info("="*70)
    
    # Generate visualizations
    logger.info("\n📊 Generating visualizations...")
    try:
        os.makedirs(cfg.training.checkpoint_dir, exist_ok=True)
        plot_training_curves(history, cfg.training.checkpoint_dir)
        
        final_metrics = {
            'best_val_auc': best_auc,
            'final_val_loss': history['val_loss'][-1],
            'final_val_f1': history['val_f1'][-1],
            'final_val_acc': history['val_acc'][-1],
        }
        save_metrics_json(final_metrics, history, cfg.training.checkpoint_dir)
        plot_metrics_summary(final_metrics, cfg.training.checkpoint_dir)
        
        logger.info("✅ Visualizations saved!")
    except Exception as e:
        logger.warning(f"Visualization failed (non-fatal): {e}")
    
    return best_path


def evaluate_m5_on_test(cfg, device, m5_ckpt):
    """Evaluate M5 on test set and generate publication-quality plots."""
    logger.info("\n" + "="*70)
    logger.info("📈 EVALUATING M5 ON TEST SET")
    logger.info("="*70)
    
    # Load test data
    logger.info("📂 Loading test dataset...")
    test_ex = load_jsonl(cfg.data.processed_test)
    logger.info(f"✅ Test set: {len(test_ex)} examples")
    
    # Load model
    detector = build_detector(cfg, device)
    tokenizer = detector.tokenizer
    
    if os.path.exists(m5_ckpt):
        ckpt = load_checkpoint(m5_ckpt, device)
        detector.load_state_dict(ckpt["model_state"])
        logger.info(f"✅ Loaded checkpoint: {m5_ckpt}")
    
    detector.eval()
    
    # Create test dataloader
    test_ds = HallucinationDataset(test_ex, tokenizer, cfg.m5.max_length)
    test_ld = DataLoader(test_ds, batch_size=cfg.m5.batch_size * 2, shuffle=False, num_workers=2)
    
    # Evaluate
    logger.info("🔍 Running evaluation...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in test_ld:
            ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbl = batch["label"].to(device).float()
            
            _, preds = detector(input_ids=ids, attention_mask=mask, labels=lbl)
            
            # Ensure predictions are finite and in valid range
            preds = preds.float().clamp(0.0, 1.0)
            valid_mask = torch.isfinite(preds)
            
            if not valid_mask.all():
                logger.warning(f"Found {(~valid_mask).sum()} non-finite predictions in batch")
                # Replace non-finite values with 0.5 (neutral prediction)
                preds = torch.where(valid_mask, preds, torch.full_like(preds, 0.5))
            
            all_preds.extend(preds.cpu().numpy().flatten().tolist())
            all_labels.extend(lbl.cpu().numpy().flatten().tolist())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Handle NaN and invalid values
    logger.info(f"Raw predictions - Shape: {all_preds.shape}, NaN count: {np.isnan(all_preds).sum()}")
    
    # Clamp predictions to valid range and replace NaN with 0.5
    all_preds = np.nan_to_num(all_preds, nan=0.5)
    all_preds = np.clip(all_preds, 0.0, 1.0)
    
    logger.info(f"Cleaned predictions - Shape: {all_preds.shape}, Min: {all_preds.min():.4f}, Max: {all_preds.max():.4f}")
    
    # Verify no more NaN or inf values
    if np.isnan(all_preds).any() or np.isinf(all_preds).any():
        logger.error("❌ Predictions still contain NaN/Inf after cleaning!")
        return {}
    
    # Compute metrics
    auc = roc_auc_score(all_labels, all_preds)
    preds_binary = (all_preds > 0.5).astype(int)
    f1 = f1_score(all_labels, preds_binary)
    acc = accuracy_score(all_labels, preds_binary)
    
    metrics = {
        'Test_AUC': auc,
        'Test_F1': f1,
        'Test_Accuracy': acc,
        'Test_Precision': float(np.mean(all_labels[preds_binary == 1])) if (preds_binary == 1).any() else 0.0,
        'Test_Recall': float(np.sum((all_labels == 1) & (preds_binary == 1)) / np.sum(all_labels == 1)) if np.sum(all_labels == 1) > 0 else 0.0,
    }
    
    logger.info("\n" + "-"*70)
    logger.info("📊 TEST SET METRICS:")
    for metric_name, metric_val in metrics.items():
        logger.info(f"   {metric_name}: {metric_val:.4f}")
    logger.info("-"*70)
    
    # Generate publication-quality plots
    logger.info("\n🎨 Generating publication-quality plots...")
    results_dir = cfg.training.checkpoint_dir.replace('checkpoints', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    try:
        # ROC Curve
        roc_auc = plot_roc_curve(all_labels, all_preds, results_dir, label="M5 Hallucination Detector")
        
        # Confusion Matrix
        plot_confusion_matrix(all_labels, all_preds, results_dir, threshold=0.5)
        
        # Prediction Distribution
        plot_prediction_distribution(all_labels, all_preds, results_dir)
        
        # Calibration Curve
        plot_calibration_curve(all_labels, all_preds, results_dir)
        
        # Metrics Summary
        plot_metrics_summary(metrics, results_dir)
        
        # Comprehensive Summary Figure
        create_research_summary_figure({
            'metrics': metrics,
            'y_true': all_labels,
            'y_pred': all_preds
        }, results_dir)
        
        # Save metrics JSON
        save_metrics_json(metrics, {'test_preds': all_preds.tolist(), 'test_labels': all_labels.tolist()}, results_dir)
        
        logger.info(f"\n✅ All plots saved to: {results_dir}")
    except Exception as e:
        logger.error(f"❌ Visualization failed: {e}")
        import traceback
        traceback.print_exc()
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="CARVE Training Script")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file path")
    parser.add_argument("--stage", choices=['m5', 'joint', 'all'], default='all', help="Training stage")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild dataset")
    parser.add_argument("--eval", action="store_true", help="Run evaluation only")
    args = parser.parse_args()
    
    # Load config
    logger.info("="*70)
    logger.info("🔧 CARVE TRAINING PIPELINE")
    logger.info("="*70)
    logger.info(f"📋 Config: {args.config}")
    
    cfg = load_config(args.config)
    device = torch.device(cfg.project.device)
    
    logger.info(f"🖥️  Device: {device}")
    logger.info(f"🌱 Seed: {cfg.project.seed}")
    logger.info(f"⚙️  Mixed precision: {cfg.project.mixed_precision}")
    logger.info("="*70)
    
    # Create output directories
    os.makedirs(cfg.training.checkpoint_dir, exist_ok=True)
    os.makedirs(cfg.training.checkpoint_dir.replace('checkpoints', 'results'), exist_ok=True)
    os.makedirs(cfg.logging.log_dir, exist_ok=True)
    
    m5_ckpt = os.path.join(cfg.training.checkpoint_dir, "m5_best.pt")
    
    try:
        if args.rebuild:
            logger.info("\n🔨 Rebuilding dataset...")
            build_dataset(cfg, seed=cfg.project.seed)
        
        if args.eval:
            logger.info("\n📊 Running evaluation only...")
            evaluate_m5_on_test(cfg, device, m5_ckpt)
        else:
            if args.stage in ['m5', 'all']:
                m5_ckpt = train_m5_stage(cfg, device)
                
                if args.stage == 'all':
                    logger.info("\n✅ M5 training complete!")
                    evaluate_m5_on_test(cfg, device, m5_ckpt)
            
            if args.stage == 'joint':
                logger.warning("Joint training not implemented in this script yet.")
        
        logger.info("\n" + "="*70)
        logger.info("🎉 TRAINING PIPELINE COMPLETE!")
        logger.info("="*70)
        logger.info(f"📁 Checkpoints: {cfg.training.checkpoint_dir}")
        logger.info(f"📁 Results: {cfg.training.checkpoint_dir.replace('checkpoints', 'results')}")
        logger.info(f"📁 Logs: {cfg.logging.log_dir}")
        logger.info("="*70)
        
    except KeyboardInterrupt:
        logger.info("\n⚠️  Training interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

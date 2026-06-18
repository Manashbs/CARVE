"""
utils/visualization.py
Publication-quality visualization utilities for training metrics and evaluation results.
Generates plots suitable for research papers: ROC curves, confusion matrices, loss curves, etc.
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
import torch

# Set publication-quality defaults
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams.update({
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (10, 6),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
})


def plot_training_curves(history: Dict, save_dir: str = "outputs/results"):
    """
    Plot training and validation loss/metrics curves.
    
    Args:
        history: Dict with keys like 'train_loss', 'val_loss', 'train_auc', 'val_auc'
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('M5 Hallucination Detector - Training Metrics', fontsize=16, fontweight='bold')
    
    epochs = np.arange(1, len(history.get('train_loss', [])) + 1)
    
    # Loss
    if 'train_loss' in history and 'val_loss' in history:
        axes[0, 0].plot(epochs, history['train_loss'], marker='o', label='Train Loss', linewidth=2)
        axes[0, 0].plot(epochs, history['val_loss'], marker='s', label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss (BCE)')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # AUC
    if 'train_auc' in history and 'val_auc' in history:
        axes[0, 1].plot(epochs, history['train_auc'], marker='o', label='Train AUC', linewidth=2)
        axes[0, 1].plot(epochs, history['val_auc'], marker='s', label='Val AUC', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('AUC Score')
        axes[0, 1].set_title('AUC Score')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_ylim([0.0, 1.05])
    
    # F1
    if 'train_f1' in history and 'val_f1' in history:
        axes[1, 0].plot(epochs, history['train_f1'], marker='o', label='Train F1', linewidth=2)
        axes[1, 0].plot(epochs, history['val_f1'], marker='s', label='Val F1', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_ylim([0.0, 1.05])
    
    # Accuracy
    if 'train_acc' in history and 'val_acc' in history:
        axes[1, 1].plot(epochs, history['train_acc'], marker='o', label='Train Acc', linewidth=2)
        axes[1, 1].plot(epochs, history['val_acc'], marker='s', label='Val Acc', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].set_ylim([0.0, 1.05])
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()


def plot_roc_curve(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str = "outputs/results", label: str = "M5 Detector"):
    """
    Plot ROC curve for binary classification.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        save_dir: Directory to save plot
        label: Label for the curve
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'{label} (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve - Hallucination Detection', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(save_dir, "roc_curve.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()
    
    return roc_auc


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str = "outputs/results", threshold: float = 0.5):
    """
    Plot confusion matrix heatmap.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        save_dir: Directory to save plot
        threshold: Decision threshold
    """
    os.makedirs(save_dir, exist_ok=True)
    
    y_pred_binary = (y_pred > threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)
    
    plt.figure(figsize=(9, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'label': 'Count'},
                xticklabels=['Grounded', 'Hallucinated'],
                yticklabels=['Grounded', 'Hallucinated'],
                annot_kws={'size': 14, 'weight': 'bold'})
    plt.title(f'Confusion Matrix (threshold={threshold:.2f})', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    save_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()
    
    return cm


def plot_prediction_distribution(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str = "outputs/results"):
    """
    Plot histogram of prediction scores for both classes.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        save_dir: Directory to save plot
    """
    os.makedirs(save_dir, exist_ok=True)
    
    grounded = y_pred[y_true == 0]
    hallucinated = y_pred[y_true == 1]
    
    plt.figure(figsize=(12, 7))
    plt.hist(grounded, bins=30, alpha=0.6, label='Grounded (True Negatives)', color='green', edgecolor='black')
    plt.hist(hallucinated, bins=30, alpha=0.6, label='Hallucinated (True Positives)', color='red', edgecolor='black')
    plt.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
    plt.xlabel('Predicted Probability of Hallucination', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Predictions by Ground Truth Class', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3, axis='y')
    
    save_path = os.path.join(save_dir, "prediction_distribution.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()


def plot_calibration_curve(y_true: np.ndarray, y_pred: np.ndarray, save_dir: str = "outputs/results", n_bins: int = 10):
    """
    Plot calibration curve (reliability diagram).
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted probabilities
        save_dir: Directory to save plot
        n_bins: Number of bins
    """
    os.makedirs(save_dir, exist_ok=True)
    
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_accs = []
    bin_confs = []
    bin_counts = []
    
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_pred >= lo) & (y_pred < hi)
        if mask.sum() > 0:
            bin_accs.append(y_true[mask].mean())
            bin_confs.append(y_pred[mask].mean())
            bin_counts.append(mask.sum())
        else:
            bin_accs.append(0)
            bin_confs.append((lo + hi) / 2)
            bin_counts.append(0)
    
    plt.figure(figsize=(10, 8))
    plt.scatter(bin_confs, bin_accs, s=[c*2 for c in bin_counts], alpha=0.6, edgecolor='black', linewidth=1.5)
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfectly Calibrated')
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.xlabel('Mean Predicted Probability', fontsize=12)
    plt.ylabel('Empirical Probability (Accuracy)', fontsize=12)
    plt.title('Calibration Curve (Reliability Diagram)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(save_dir, "calibration_curve.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()


def plot_metrics_summary(metrics: Dict, save_dir: str = "outputs/results"):
    """
    Create a summary plot of all metrics as a bar chart.
    
    Args:
        metrics: Dict of metric_name -> value
        save_dir: Directory to save plot
    """
    os.makedirs(save_dir, exist_ok=True)
    
    names = list(metrics.keys())
    values = list(metrics.values())
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(names, values, color=sns.color_palette("husl", len(names)), edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Evaluation Metrics Summary', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.1])
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    save_path = os.path.join(save_dir, "metrics_summary.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()


def save_metrics_json(metrics: Dict, history: Dict, save_dir: str = "outputs/results"):
    """
    Save metrics and history as JSON for reference.
    
    Args:
        metrics: Final evaluation metrics
        history: Training history
        save_dir: Directory to save JSON
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Convert numpy arrays to lists for JSON serialization
    history_serializable = {}
    for k, v in history.items():
        if isinstance(v, np.ndarray):
            history_serializable[k] = v.tolist()
        elif isinstance(v, list):
            history_serializable[k] = [float(x) if isinstance(x, (np.floating, float)) else x for x in v]
        else:
            history_serializable[k] = v
    
    metrics_serializable = {}
    for k, v in metrics.items():
        if isinstance(v, (np.floating, np.integer)):
            metrics_serializable[k] = float(v)
        else:
            metrics_serializable[k] = v
    
    data = {
        'metrics': metrics_serializable,
        'history': history_serializable
    }
    
    save_path = os.path.join(save_dir, "metrics.json")
    with open(save_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"✅ Saved: {save_path}")


def create_research_summary_figure(results: Dict, save_dir: str = "outputs/results"):
    """
    Create a comprehensive figure summarizing all results suitable for a paper.
    
    Args:
        results: Dict containing 'metrics', 'y_true', 'y_pred'
        save_dir: Directory to save figure
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    metrics = results.get('metrics', {})
    y_true = results.get('y_true', np.array([]))
    y_pred = results.get('y_pred', np.array([]))
    
    # ROC Curve
    if len(y_true) > 0 and len(y_pred) > 0:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)
        ax1 = fig.add_subplot(gs[0, :2])
        ax1.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'AUC = {roc_auc:.3f}')
        ax1.plot([0, 1], [0, 1], 'k--', lw=2)
        ax1.set_xlabel('FPR')
        ax1.set_ylabel('TPR')
        ax1.set_title('ROC Curve')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Confusion Matrix
        y_pred_binary = (y_pred > 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred_binary)
        ax2 = fig.add_subplot(gs[0, 2])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2, cbar=False,
                    xticklabels=['G', 'H'], yticklabels=['G', 'H'])
        ax2.set_title('Confusion Matrix')
        ax2.set_ylabel('True')
        ax2.set_xlabel('Pred')
    
    # Metrics Summary
    if metrics:
        ax3 = fig.add_subplot(gs[1, :])
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        colors = sns.color_palette("husl", len(metric_names))
        bars = ax3.bar(metric_names, metric_values, color=colors, edgecolor='black', linewidth=1.5)
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        ax3.set_ylabel('Score')
        ax3.set_title('Evaluation Metrics')
        ax3.set_ylim([0, 1.1])
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax3.grid(True, alpha=0.3, axis='y')
    
    # Prediction Distribution
    if len(y_true) > 0 and len(y_pred) > 0:
        ax4 = fig.add_subplot(gs[2, 0])
        grounded = y_pred[y_true == 0]
        hallucinated = y_pred[y_true == 1]
        ax4.hist(grounded, bins=20, alpha=0.6, label='Grounded', color='green')
        ax4.hist(hallucinated, bins=20, alpha=0.6, label='Hallucinated', color='red')
        ax4.set_xlabel('Predicted Probability')
        ax4.set_ylabel('Count')
        ax4.set_title('Prediction Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Calibration Curve
        ax5 = fig.add_subplot(gs[2, 1])
        bins = np.linspace(0, 1, 11)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        bin_accs = []
        bin_confs = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (y_pred >= lo) & (y_pred < hi)
            if mask.sum() > 0:
                bin_accs.append(y_true[mask].mean())
                bin_confs.append(y_pred[mask].mean())
        ax5.scatter(bin_confs, bin_accs, s=100, alpha=0.6, edgecolor='black')
        ax5.plot([0, 1], [0, 1], 'k--', lw=2)
        ax5.set_xlim([0, 1])
        ax5.set_ylim([0, 1])
        ax5.set_xlabel('Mean Predicted Prob')
        ax5.set_ylabel('Empirical Prob')
        ax5.set_title('Calibration Curve')
        ax5.grid(True, alpha=0.3)
        
        # Text Summary
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.axis('off')
        summary_text = "📊 SUMMARY\n" + "-" * 20 + "\n"
        for metric, value in list(metrics.items())[:5]:
            summary_text += f"{metric}: {value:.4f}\n"
        ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    fig.suptitle('M5 Hallucination Detector - Comprehensive Results', fontsize=16, fontweight='bold')
    save_path = os.path.join(save_dir, "comprehensive_results.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

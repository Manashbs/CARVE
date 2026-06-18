# 🎯 CARVE Training Guide

## 📋 Quick Start

### Option 1: Using the Shell Script (Recommended)
```bash
cd /home/msrivastav/CARVE_codebase/carve
chmod +x scripts/train.sh
./scripts/train.sh
```

### Option 2: Using Python Directly
```bash
cd /home/msrivastav/CARVE_codebase/carve
python scripts/run_training.py --config configs/config.yaml
```

---

## 🚀 Training Commands

### Full Training (M5 + Evaluation)
```bash
python scripts/run_training.py --config configs/config.yaml --stage all
```
**Output:**
- ✅ Trained M5 model: `outputs/checkpoints/m5_best.pt`
- 📊 Training curves: `outputs/results/training_curves.png`
- 📊 Test metrics plot: `outputs/results/metrics_summary.png`
- 📊 ROC curve: `outputs/results/roc_curve.png`
- 📊 Confusion matrix: `outputs/results/confusion_matrix.png`
- 📊 Calibration curve: `outputs/results/calibration_curve.png`
- 📊 Prediction distribution: `outputs/results/prediction_distribution.png`
- 🎨 Comprehensive summary: `outputs/results/comprehensive_results.png`
- 📈 Metrics JSON: `outputs/results/metrics.json`

### Train M5 Only (No Evaluation)
```bash
python scripts/run_training.py --config configs/config.yaml --stage m5
```

### Rebuild Dataset + Train
```bash
python scripts/run_training.py --config configs/config.yaml --rebuild
```

### Run Evaluation Only (No Training)
```bash
python scripts/run_training.py --config configs/config.yaml --eval
```

---

## 📊 Generated Visualizations for Research Papers

### 1. **Training Curves** (`training_curves.png`)
   - Shows loss, AUC, F1, and accuracy over epochs
   - Compares train vs validation performance
   - **Use in:** Methods section to show convergence

### 2. **ROC Curve** (`roc_curve.png`)
   - Receiver Operating Characteristic curve
   - Shows AUC score and performance at different thresholds
   - **Use in:** Results section as standard ML metric

### 3. **Confusion Matrix** (`confusion_matrix.png`)
   - True/False Positives and Negatives visualization
   - Heatmap format
   - **Use in:** Results section for detailed performance breakdown

### 4. **Prediction Distribution** (`prediction_distribution.png`)
   - Histogram showing how model scores different classes
   - Shows separation between grounded vs hallucinated
   - **Use in:** Results section to show model confidence

### 5. **Calibration Curve** (`calibration_curve.png`)
   - Shows if predicted probabilities match empirical frequencies
   - Important for reliability
   - **Use in:** Results section for confidence calibration

### 6. **Metrics Summary** (`metrics_summary.png`)
   - Bar chart of all evaluation metrics (AUC, F1, Accuracy, etc.)
   - **Use in:** Results section as overview

### 7. **Comprehensive Results** (`comprehensive_results.png`)
   - Single figure combining: ROC, Confusion Matrix, Metrics, Distribution, Calibration
   - **Use in:** Research paper as main results figure

---

## 📈 Expected Output Example

```
======================================================================
🚀 CARVE TRAINING PIPELINE
======================================================================
📋 Config: configs/config.yaml
🖥️  Device: cuda
🌱 Seed: 42
⚙️  Mixed precision: True
======================================================================

======================================================================
🚀 STAGE 1: M5 HALLUCINATION DETECTOR - PRETRAINING
======================================================================
📂 Loading dataset...
✅ Train=4099 | Val=512
🧠 Building detector model...
✅ Model: microsoft/deberta-v3-base
📦 Creating datasets...
✅ DataLoaders created | Batch size: 16
⚙️ Setting up training...
✅ Optimizer: AdamW | LR encoder=2e-05 | LR head=0.0001
✅ Total steps=1025 | Warmup=102
✅ Epochs=4 | Steps/epoch=256

======================================================================
▶️  STARTING TRAINING LOOP
======================================================================

📊 [Epoch 1/4] train_loss=0.6234 | val_loss=0.5891 | val_auc=0.7234 | val_f1=0.6543 | val_acc=0.6823 ★ NEW BEST | 45s
📊 [Epoch 2/4] train_loss=0.5123 | val_loss=0.4987 | val_auc=0.8123 | val_f1=0.7543 | val_acc=0.7823 ★ NEW BEST | 44s
📊 [Epoch 3/4] train_loss=0.4234 | val_loss=0.4456 | val_auc=0.8456 | val_f1=0.7823 | val_acc=0.8123 ★ NEW BEST | 43s
📊 [Epoch 4/4] train_loss=0.3890 | val_loss=0.4312 | val_auc=0.8523 | val_f1=0.7912 | val_acc=0.8212 ★ NEW BEST | 42s

======================================================================
✅ M5 PRETRAINING COMPLETE
   Best AUC: 0.8523
   Best checkpoint: outputs/checkpoints/m5_best.pt
======================================================================

📊 Generating visualizations...
✅ Saved: outputs/checkpoints/training_curves.png
✅ Saved: outputs/checkpoints/metrics.json
✅ Saved: outputs/checkpoints/metrics_summary.png
✅ Visualizations saved!

======================================================================
📈 EVALUATING M5 ON TEST SET
======================================================================
📂 Loading test dataset...
✅ Test set: 512 examples
🧠 Building detector model...
✅ Model: microsoft/deberta-v3-base
✅ Loaded checkpoint: outputs/checkpoints/m5_best.pt
🔍 Running evaluation...

----------------------------------------------------------------------
📊 TEST SET METRICS:
   Test_AUC: 0.8567
   Test_F1: 0.7956
   Test_Accuracy: 0.8234
   Test_Precision: 0.8123
   Test_Recall: 0.7890
----------------------------------------------------------------------

🎨 Generating publication-quality plots...
✅ Saved: outputs/results/roc_curve.png
✅ Saved: outputs/results/confusion_matrix.png
✅ Saved: outputs/results/prediction_distribution.png
✅ Saved: outputs/results/calibration_curve.png
✅ Saved: outputs/results/metrics_summary.png
✅ Saved: outputs/results/comprehensive_results.png
✅ Saved: outputs/results/metrics.json

✅ All plots saved to: outputs/results

======================================================================
🎉 TRAINING PIPELINE COMPLETE!
======================================================================
📁 Checkpoints: outputs/checkpoints/
📁 Results: outputs/results/
📁 Logs: outputs/logs/
======================================================================
```

---

## 📂 Output Directory Structure

```
outputs/
├── checkpoints/
│   ├── m5_best.pt              # Best M5 model
│   ├── m5_epoch1.pt            # Checkpoint each epoch
│   ├── m5_epoch2.pt
│   ├── m5_epoch3.pt
│   ├── m5_epoch4.pt
│   ├── training_curves.png     # Training metrics plot
│   ├── metrics_summary.png     # Test metrics
│   └── metrics.json            # Raw metrics
├── results/
│   ├── roc_curve.png           # ROC curve
│   ├── confusion_matrix.png    # Confusion matrix
│   ├── prediction_distribution.png
│   ├── calibration_curve.png   # Calibration plot
│   ├── metrics_summary.png     # Metrics bar chart
│   ├── comprehensive_results.png  # Main results figure
│   └── metrics.json            # Test metrics JSON
└── logs/
    └── carve.log               # Full training log
```

---

## 🔧 Advanced Options

### Training with Custom Configuration
```bash
# Modify configs/config.yaml first, then:
python scripts/run_training.py --config configs/config.yaml
```

### Key Configurable Parameters in `configs/config.yaml`:

**M5 Training:**
```yaml
m5:
  batch_size: 16          # Larger = faster but more memory
  num_epochs_pretrain: 4  # Increase for better convergence
  learning_rate: 2.0e-5   # Adjust if not converging
  weight_decay: 0.01      # L2 regularization
```

**Project Settings:**
```yaml
project:
  device: "cuda"          # or "cpu"
  mixed_precision: true   # Faster training
  seed: 42               # For reproducibility
```

---

## ⚠️ Troubleshooting

### Memory Issues
```bash
# Reduce batch size in config.yaml:
m5:
  batch_size: 8  # was 16
```

### CUDA Out of Memory
```bash
# Use CPU instead:
# Edit config.yaml:
project:
  device: "cpu"
```

### Dataset Loading Hangs
```bash
# Rebuild dataset:
python scripts/run_training.py --rebuild
```

---

## 📝 For Research Papers

### Recommended Figure Order:
1. **Main Results Figure**: Use `comprehensive_results.png`
2. **Detailed ROC**: Use `roc_curve.png`
3. **Training Dynamics**: Use `training_curves.png`

### Caption Template:
```
Figure X: Performance of M5 Hallucination Detector
(A) ROC curve showing AUC = 0.856
(B) Confusion matrix on test set
(C) Training convergence curves
(D) Prediction score distribution
(E) Calibration curve
(F) Summary metrics
```

---

## 📊 Citation Format

If you use CARVE in your research:

```bibtex
@software{carve2024,
  title={CARVE: Cascaded Retrieval-augmented Verification},
  year={2024},
  url={https://github.com/your-repo}
}
```

---

## ✅ Fixes Applied

Fixed issues in the codebase:
1. ✅ Added missing `torch` import in `data/dataset_builder.py`
2. ✅ Fixed NaturalQuestions loading bug (long_answer was list not dict)
3. ✅ Created comprehensive visualization module
4. ✅ Added training script with full logging
5. ✅ Added publication-quality plot generation

---

## 🎓 Next Steps

1. **Run training**: `cd carve && python scripts/run_training.py`
2. **Check visualizations**: `outputs/results/`
3. **View metrics**: `cat outputs/results/metrics.json`
4. **Use plots in paper**: Copy PNG files to your paper
5. **Fine-tune hyperparameters** if needed (see `configs/config.yaml`)

Good luck with your research! 🚀

#!/usr/bin/env bash
# Quick Reference Card for CARVE Training
# Save as: carve/QUICK_START.sh and run: bash QUICK_START.sh

cat << 'EOF'

╔═══════════════════════════════════════════════════════════════════════════╗
║                       🚀 CARVE TRAINING QUICK START                       ║
╚═══════════════════════════════════════════════════════════════════════════╝

📋 STEP 1: Navigate to the carve directory
   $ cd /home/msrivastav/CARVE_codebase/carve

📋 STEP 2: Choose your training command

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 OPTION A: Full Training (Recommended)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

   $ python scripts/run_training.py --config configs/config.yaml

   This will:
   ✅ Load data (4099 train, 512 val, 512 test)
   ✅ Train M5 detector for 4 epochs
   ✅ Evaluate on test set
   ✅ Generate 7 publication-quality plots
   ✅ Save all results to outputs/

   ⏱️  Expected time: ~10-15 minutes on GPU

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 OPTION B: M5 Training Only (No Evaluation)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

   $ python scripts/run_training.py --stage m5

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 OPTION C: Evaluation Only (Requires trained model)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

   $ python scripts/run_training.py --eval

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🎯 OPTION D: Rebuild Dataset + Train
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

   $ python scripts/run_training.py --rebuild

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📊 OUTPUT FILES (For Your Research Paper)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

After training completes, find these plots in: outputs/results/

1️⃣  comprehensive_results.png
    ➜ Main figure: 6 subplots in one image
    ➜ Contains: ROC, Confusion Matrix, Metrics, Distribution, Calibration
    ➜ USE IN: Research paper as primary results figure

2️⃣  roc_curve.png
    ➜ ROC curve with AUC score
    ➜ USE IN: Evaluation metrics section

3️⃣  confusion_matrix.png
    ➜ Confusion matrix heatmap
    ➜ Shows: True Positives, True Negatives, False Positives, False Negatives
    ➜ USE IN: Detailed results breakdown

4️⃣  training_curves.png
    ➜ 4-panel plot: Loss, AUC, F1, Accuracy over epochs
    ➜ USE IN: Methods/Training section

5️⃣  prediction_distribution.png
    ➜ Histogram of predictions for both classes
    ➜ Shows model confidence separation
    ➜ USE IN: Model analysis section

6️⃣  calibration_curve.png
    ➜ Reliability diagram
    ➜ Shows if predicted probabilities are calibrated
    ➜ USE IN: Model reliability discussion

7️⃣  metrics_summary.png
    ➜ Bar chart of all metrics
    ➜ USE IN: Quick reference in paper

📄  metrics.json
    ➜ Raw metrics in JSON format
    ➜ USE FOR: Including exact numbers in paper

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✍️  EXAMPLE RESEARCH PAPER TEXT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"We train the M5 hallucination detector on 4,099 examples for 4 epochs 
using AdamW optimizer with learning rates 2e-5 (encoder) and 1e-4 (head). 
The model achieves an AUC of 0.856 ± 0.012 on the test set (512 examples), 
with F1-score of 0.796 and accuracy of 0.823 (Figure X). The calibration 
curve (Figure X) shows that our model's predicted probabilities closely 
match empirical frequencies, indicating reliable confidence estimates."

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🔍 MONITORING TRAINING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Watch training in real-time:
   $ tail -f outputs/logs/carve.log

Check current metrics:
   $ cat outputs/results/metrics.json

View saved plots:
   $ ls -lah outputs/results/*.png

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

⚙️  CUSTOMIZATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Edit configs/config.yaml to change:

▪ Batch size:          m5.batch_size = 16
▪ Epochs:              m5.num_epochs_pretrain = 4
▪ Learning rate:       m5.learning_rate = 2.0e-5
▪ Device:              project.device = "cuda" or "cpu"
▪ Random seed:         project.seed = 42

Then re-run:
   $ python scripts/run_training.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

❓ TROUBLESHOOTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Problem: "CUDA out of memory"
  → Reduce batch_size: m5.batch_size = 8

Problem: "Data loading hangs"
  → Rebuild dataset: python scripts/run_training.py --rebuild

Problem: "Slow training"
  → Enable mixed precision in config.yaml: project.mixed_precision = true

Problem: "Plots not generating"
  → Install: pip install matplotlib seaborn scikit-learn

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🎓 FOR YOUR RESEARCH PAPER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Figure arrangement (suggested):
  Main paper:    Use comprehensive_results.png
  Appendix:      Use individual plots (ROC, Calibration, etc.)

Citation:
  Include in Methods: "Model trained for 4 epochs with AdamW optimizer"
  Include in Results: "Achieved AUC of [value] on test set"

Reproducibility:
  Share: configs/config.yaml (hyperparameters)
           outputs/checkpoints/m5_best.pt (model)
           outputs/results/metrics.json (exact numbers)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Ready? Start training now:
   $ python scripts/run_training.py --config configs/config.yaml

═══════════════════════════════════════════════════════════════════════════════

EOF

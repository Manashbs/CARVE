#!/bin/bash
# scripts/train.sh
# Simple training launch script for CARVE

set -e

echo "=============================================================================="
echo "🚀 CARVE TRAINING PIPELINE"
echo "=============================================================================="
echo ""
echo "📝 USAGE:"
echo "   ./scripts/train.sh           # Full training (M5 + evaluation)"
echo "   ./scripts/train.sh m5        # Train M5 only"
echo "   ./scripts/train.sh eval      # Evaluation only"
echo "   ./scripts/train.sh rebuild   # Rebuild dataset first"
echo ""
echo "=============================================================================="

# Default stage
STAGE="all"
REBUILD=false
EVAL=false

# Parse arguments
if [ "$1" == "m5" ]; then
    STAGE="m5"
elif [ "$1" == "eval" ]; then
    EVAL=true
elif [ "$1" == "rebuild" ]; then
    REBUILD=true
fi

# Check if we're in the right directory
if [ ! -f "configs/config.yaml" ]; then
    echo "❌ Error: configs/config.yaml not found"
    echo "   Please run this script from the carve/ directory"
    exit 1
fi

# Run training
echo ""
echo "⏱️  Starting at $(date)"
echo ""

python scripts/run_training.py \
    --config configs/config.yaml \
    --stage "$STAGE" \
    $([ "$REBUILD" = true ] && echo "--rebuild") \
    $([ "$EVAL" = true ] && echo "--eval")

echo ""
echo "✅ Complete at $(date)"
echo ""
echo "📁 Check results in:"
echo "   - Checkpoints: outputs/checkpoints/"
echo "   - Results: outputs/results/"
echo "   - Logs: outputs/logs/"
echo ""

#!/bin/bash
set -e

echo "========================================="
echo "  FocusGuard AI - Backend Startup"
echo "========================================="

DATA_DIR="/app/data"
MODEL_DIR="/app/models"

mkdir -p $DATA_DIR $MODEL_DIR

# Step 1: Generate synthetic data if not present
if [ ! -f "$DATA_DIR/daily_metrics.json" ]; then
  echo ""
  echo "[1/3] Generating synthetic dataset..."
  python -c "
import sys
sys.path.insert(0, '/app')
from data_generator.generator import generate_dataset, save_dataset
data = generate_dataset(n_users=10, n_days=30)
save_dataset(data, output_dir='$DATA_DIR')
print('Dataset ready.')
"
else
  echo "[1/3] Dataset already exists, skipping generation"
fi

# Step 2: Train ML models if not present
if [ ! -f "$MODEL_DIR/focus_score_model.pkl" ]; then
  echo ""
  echo "[2/3] Training ML models..."
  python -c "
import sys
sys.path.insert(0, '/app')
from ml_engine.engine import train_all_models
train_all_models(data_dir='$DATA_DIR', model_dir='$MODEL_DIR')
"
else
  echo "[2/3] Models already trained, skipping"
fi

# Step 3: Start FastAPI server
echo ""
echo "[3/3] Starting FastAPI server..."
echo ""
exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

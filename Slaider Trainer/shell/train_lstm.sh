#!/bin/bash
# script.sh

TASK=$1  # First argument becomes the task
POST=$2  # Second argument becomes the post_discharge mortality option

echo "Starting LSTM Training for task: $TASK..."
python pipeline/LSTM_scripts/train_lstm.py \
    --dataset CAPAI \
    --max_seq_length 240 \
    --task "$TASK" \
    --post "$POST"
echo "Training complete!"
#!/bin/bash
# script.sh

TASK=$1  # First argument becomes the task

echo "Starting LSTM Training for task: $TASK..."
python pipeline/LSTM\ scripts/train_lstm.py \
    --dataset CAPAI \
    --max_seq_length 240 \
    --task "$TASK" \
    --post y
echo "Training complete!"
#!/bin/bash
# script.sh

echo "Starting LSTM Training..."
python pipeline/LSTM\ scripts/train_lstm.py \
    --dataset CAPAI \
    --max_seq_length 240 \
    --post y
echo "Training complete!"
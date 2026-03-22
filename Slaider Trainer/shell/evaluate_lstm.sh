#!/bin/bash
# script.sh

TASK=$1  # First argument becomes the task
DS=$2 # Second argument is the dataset

echo "Starting LSTM Evaluation for task: $TASK on dataset $DS..."
python pipeline/evaluate_model.py \
    --model lstm\
    --task "$TASK" \
    --dataset "$DS" \
echo "Evaluation complete!"
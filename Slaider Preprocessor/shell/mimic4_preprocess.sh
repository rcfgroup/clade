#!/bin/bash
# script.sh

echo "Starting preprocessing MIMIC-IV..."
python -m mimic4benchmark.scripts.extract_subjects_iv ./Raw\ Datasets/mimic-iv-clinical-database ./Preprocessed\ Datasets/MIMIC4
python -m mimic4benchmark.scripts.validate_events ./Preprocessed\ Datasets/MIMIC4
python -m mimic4benchmark.scripts.extract_episodes_from_subjects ./Preprocessed\ Datasets/MIMIC4
python -m mimic4benchmark.scripts.split_train_and_test ./Preprocessed\ Datasets/MIMIC4
python -m mimic4benchmark.scripts.create_task_datasets ./Preprocessed\ Datasets/MIMIC4 ./Task\ Datasets/MIMIC4/
python -m mimic4benchmark.scripts.split_train_val ./Task\ Datasets/MIMIC4/
echo "MIMIC-IV preprocessing completed!"
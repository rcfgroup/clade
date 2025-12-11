#!/bin/bash
# script.sh

echo "Starting MIMIC-IV preprocessing..."
python -m pipeline.mimic4scripts.extract_subjects_iv ./Raw\ Datasets/mimic-iv-clinical-database ./Preprocessed\ Datasets/MIMIC4
python -m pipeline.mimic4scripts.validate_events ./Preprocessed\ Datasets/MIMIC4
python -m pipeline.mimic4scripts.extract_episodes_from_subjects ./Preprocessed\ Datasets/MIMIC4 --category_sys US\>Local_numeric --normalizer_config_file ./pipeline/resources/capai_normalizer_config.json
python -m pipeline.split_train_and_test ./Preprocessed\ Datasets/MIMIC4
python -m pipeline.mimic4scripts.create_task_datasets ./Preprocessed\ Datasets/MIMIC4 ./Task\ Datasets/MIMIC4/
python -m pipeline.split_train_val ./Task\ Datasets/MIMIC4/
echo "MIMIC-IV preprocessing complete!"
#!/bin/bash
# script.sh

echo "Starting CAP-AI preprocessing..."
python -m pipeline.capai_scripts.extract_subjects ./Raw\ Datasets/capai ./Preprocessed\ Datasets/CAPAI --make_cohort_config_file y
python -m pipeline.capai_scripts.extract_episodes_from_subjects ./Preprocessed\ Datasets/CAPAI --category_sys UK\>Local_numeric --normalizer_config_file ./pipeline/resources/capai_normalizer_config.json
python -m pipeline.split_train_and_test ./Preprocessed\ Datasets/CAPAI
python -m pipeline.capai_scripts.create_task_dataset ./Preprocessed\ Datasets/CAPAI ./Task\ Datasets/CAPAI/
python -m pipeline.split_train_val ./Task\ Datasets/CAPAI/
echo "CAP-AI preprocessing complete!"
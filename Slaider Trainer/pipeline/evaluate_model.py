"""
Developed on Sunday March 1 2026

Description:

The code extracts data from raw task csv files in the preprocessing directory to postprocess and build production torch datasets (if needed). 

Then proceeds to evaluate a benchmark model on a specific dataset, and produce an evaluation report.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os  
import sys  
import torch
import argparse  
from util import load_model, postprocess_to_torch_format  

def main():
    """
    Main Script
    """
    # Create command-line argument parser for training
    parser = argparse.ArgumentParser(description="Evaluate a specific model on EHR data.")

    # Dataset name
    parser.add_argument('model', type=str, help="Name of the model to be evaluated (e.g., lstm).")
    parser.add_argument('task', type=str, help="Task to evaluate.")
    parser.add_argument('dataset', type=str, help="Name of the dataset to evaluate the model on (e.g., MIMIC4, CAPAI).")
    parser.add_argument('--pre_dataset_dir', type=str, help="Directory containing preprocessed task datasets.", default=os.path.join(os.path.dirname(__file__), '../../Slaider Preprocessor/Task Datasets'))
    parser.add_argument('--post_dataset_dir', type=str, help="Directory containing postprocessed torch datasets.", default=os.path.join(os.path.dirname(__file__), '../Torch Datasets'))
    parser.add_argument('--checkpoint_dir', type=str, help="Directory containing pretrained models.", default=os.path.join(os.path.dirname(__file__), '../Checkpoints'))

    args, _ = parser.parse_known_args()

    # Read the model
    try:
        model_path = [os.path.join(args.checkpoint_dir, f) for f in os.listdir(args.checkpoint_dir) if f.endswith(".pth") and args.model in f and args.task in f][0]
    except IndexError:
        print(f"No .pth file found containing '{args.model}' and '{args.task}' in {args.checkpoint_dir}")
        exit(1)  
    model, model_metadata, config = load_model(task=args.task, checkpoint_path=model_path) 
    is_internal = model_metadata['training_set_metadata']['dataset_name'] == args.dataset                                                                                               # Determine if internal or external dataset
    files_to_evaluate = ['test.pt'] if is_internal else ['train.pt', 'val.pt', 'test.pt']

    # Check if dataset needs conversion
    dataset_path = os.path.join(args.post_dataset_dir, args.dataset)
    files_exist = all(os.path.exists(os.path.join(dataset_path, file)) for file in files_to_evaluate)

    if not files_exist:
        # Check required directories based on dataset type
        required_dirs = ['test']
        if not is_internal:
            required_dirs.append('train')
        
        # Verify all required directories exist
        missing_dirs = [d for d in required_dirs 
                    if not os.path.exists(os.path.join(args.pre_dataset_dir, args.dataset, d))]
        
        if missing_dirs:
            raise FileNotFoundError(
                f"Input directory not found for {'internal' if is_internal else 'external'} dataset: {args.dataset}. "
                f"Missing: {missing_dirs}"
            )
        
        # Create dataset and convert
        os.makedirs(dataset_path, exist_ok=True)
        postprocess_to_torch_format(
            dataset=args.dataset, 
            task_csv_dir=args.pre_dataset_dir, 
            save_post_dir=args.post_dataset_dir, 
            post_mortality=model_metadata['training_set_metadata']['post_mortality']
            )

    # Evaluate on dataset splits one by one (test split only in case of internal dataset)
    for file in files_to_evaluate:
        # Load the torch dataset
        eval_dataset = torch.load(os.path.join(args.post_dataset_dir, args.dataset, file))

        # Compatibility checks
        # Label compatibility check
        if args.task not in eval_dataset['metadata']['labels']['names']:
            raise ValueError(
                f"Task label '{args.task}' not found in dataset labels. "
                f"Available labels: {eval_dataset['metadata']['labels']['names']}"
            )

        # Mortality definition compatibility check
        model_post_mortality = model_metadata['training_set_metadata']['post_mortality']
        dataset_post_mortality = eval_dataset['metadata']['post_mortality']

        if model_post_mortality != dataset_post_mortality:
            raise ValueError(
                f"Mortality definition mismatch: Model uses post_mortality={model_post_mortality}, "
                f"Dataset uses post_mortality={dataset_post_mortality}. "
                f"Delete torch dataset and rerun to reload the correct dataset or check if the preprocessed task files have the correct mortality label."
            )

        # Feature compatibility check
        dataset_features = set(
            eval_dataset['metadata']['dynamic_features']['names'] + 
            eval_dataset['metadata']['static_features']['names']
        )

        model_features = set(
            list(model_metadata['dynamic_feat_description'].keys()) + 
            list(model_metadata['static_feat_description'].keys())
        )

        if not model_features.issubset(dataset_features):
            missing_features = model_features - dataset_features
            raise ValueError(
                f"Feature incompatibility: The following model features are missing from dataset: {missing_features}\n"
                f"Model features: {model_features}\n"
                f"Dataset features: {dataset_features}"
            )

        # Execute evaluation here
        # (your evaluation code)

if __name__ == '__main__':
    main()
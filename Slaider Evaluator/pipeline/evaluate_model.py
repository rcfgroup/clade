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
from util import load_model

def main():
    """
    Main Script
    """
    # Create command-line argument parser for training
    parser = argparse.ArgumentParser(description="Evaluate a specific model on EHR data.")

    # Dataset name
    parser.add_argument('model', type=str, help="Name of the model (e.g., lstm).")
    parser.add_argument('task', type=str, help="Task on which to evaluate the model.")
    parser.add_argument('dataset', type=str, help="Name of the dataset (e.g., MIMIC4, CAPAI).")
    parser.add_argument('--pre_dataset_dir', type=str, help="Directory containing preprocessed task datasets.", default=os.path.join(os.path.dirname(__file__), '../../Slaider Preprocessor/Task Datasets'))
    parser.add_argument('--post_dataset_dir', type=str, help="Directory containing postprocessed torch datasets.", default=os.path.join(os.path.dirname(__file__), '../Torch Datasets'))
    parser.add_argument('--checkpoint_dir', type=str, help="Directory containing pretrained models.", default=os.path.join(os.path.dirname(__file__), '../../Slaider Trainer/Checkpoints'))

    args, _ = parser.parse_known_args()

    # Read the model
    try:
        model_path = [os.path.join(args.checkpoint_dir, f) for f in os.listdir(args.checkpoint_dir) if f.endswith(".pth") and args.model in f and args.task in f][0]
    except IndexError:
        print(f"No .pth file found containing '{args.model}' and '{args.task}' in {args.checkpoint_dir}")
        exit  
    model, model_metadata, config = load_model(task=args.task, checkpoint_path=model_path) 

    # Read the dataset
    # Check if dataset torch conversion is needed
    if model_metadata['training_set_metadata']['metadata']['dataset_name'] == args.model:
        if not os.path.exists(os.path.join(args.post_dataset_dir, args.dataset)):
            if not os.path.exists(os.path.join(args.pre_dataset_dir, 'test', args.dataset)):
                raise FileNotFoundError(f"Input directory not found for internal dataset: {os.path.join(args.pre_dataset_dir, 'test', args.dataset)}. "
                                        f"Please ensure the preprocessed CSV files exist for dataset '{args.dataset}'.")
            else:
                os.makedirs(os.path.join(args.post_dataset_dir, args.dataset), exist_ok=True)
                postprocess_to_torch_format(option='internal', dataset=args.dataset, task_csv_dir=args.pre_dataset_dir, 
                    save_eval_dir=args.post_dataset_dir, post_mortality=model_metadata['training_set_metadata']['metadata']['post_mortality'])
    else:
        if not os.path.exists(os.path.join(args.post_dataset_dir, args.dataset)):
            if not os.path.exists(os.path.join(args.pre_dataset_dir, 'test', args.dataset)) or not os.path.exists(os.path.join(args.pre_dataset_dir, 'train', args.dataset)):
                raise FileNotFoundError(f"Input directory not found for external dataset: {args.dataset}. "
                                        f"Please ensure the preprocessed CSV files exist for external dataset '{args.dataset}'.")
            else:
                os.makedirs(os.path.join(args.post_dataset_dir, args.dataset), exist_ok=True)
                postprocess_to_torch_format(option='external', dataset=args.dataset, task_csv_dir=args.pre_dataset_dir, 
                    save_eval_dir=args.post_dataset_dir, post_mortality=model_metadata['training_set_metadata']['metadata']['post_mortality'])

if __name__ == '__main__':
    main()
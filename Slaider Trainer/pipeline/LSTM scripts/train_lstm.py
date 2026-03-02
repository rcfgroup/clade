"""
Developed on Thursday January 15 2026

Description:

The code extracts data from raw task csv files in the preprocessing directory to build production torch datasets (if needed). 

Then proceeds to train the LSTM model on a specific dataset, and produce a checkpoint with model metadata attached.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import sys
import os
import argparse
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from util import postprocess_to_torch_format

def main():
    """
    Main Script
    """
    # Create command-line argument parser for training
    parser = argparse.ArgumentParser(description="Train LSTM model on EHR data.")

    # Dataset name
    parser.add_argument('dataset', type=str, help="Name of the dataset (e.g., MIMIC4, CAPAI).")

    args, _ = parser.parse_known_args()

    # Model parameters / hyperparameters
    max_stay = 240                                                                                                                                                  # Maximum stay length in hours

    # Input and output directories
    child_dir = os.path.dirname(__file__)
    parent_dir = os.path.dirname(child_dir)
    gparent_dir = os.path.dirname(parent_dir)
    ggparent_dir = os.path.dirname(gparent_dir)
    input_dir = os.path.join(ggparent_dir, 'Slaider Preprocessor/Task Datasets')
    train_output_dir = os.path.join(gparent_dir, 'Torch Datasets')
    test_output_dir = os.path.join(ggparent_dir, 'Slaider Evaluator/Torch Datasets')

    # Check if dataset torch conversion is needed
    if not os.path.exists(os.path.join(train_output_dir, args.dataset)):
        if not os.path.exists(os.path.join(input_dir, args.dataset)):
            raise FileNotFoundError(f"Input directory not found: {os.path.join(input_dir, args.dataset)}. "
                                    f"Please ensure the preprocessed CSV files exist for dataset '{args.dataset}'.")
        else:
            os.makedirs(os.path.join(train_output_dir, args.dataset), exist_ok=True)
            os.makedirs(os.path.join(test_output_dir, args.dataset), exist_ok=True)
            postprocess_to_torch_format(args.dataset, input_dir, train_output_dir, test_output_dir)


if __name__ == '__main__':
    main()
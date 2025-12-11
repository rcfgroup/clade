"""
Reviewed on Thu October 23 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

The code splits the original training dataset into separate training and validation datasets for any of the ML tasks. 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import shutil
import argparse
import os
import pandas as pd

def main():
    """
    Splits the training dataset into separate training and validation sets
    using a predefined validation patient set.
    
    This function:
    1. Loads a predefined list of validation patients from a CSV file
    2. Reads the original training dataset listfile
    3. Splits patients into training and validation sets based on the predefined split
    4. Creates separate listfiles for training and validation datasets
    5. Creates a backup copy of the test dataset listfile
    
    The split is performed at the patient level to ensure no data leakage
    between training and validation sets.
    """
    
    # Set up command line argument parser for dataset splitting
    parser = argparse.ArgumentParser(description="Split train data into train and validation sets.")
    parser.add_argument('dataset_dir', type=str, help='Path to the directory which contains the dataset')
    args, _ = parser.parse_known_args()

    # Load predefined validation patient IDs from CSV file
    val_patients = set()
    if 'capai' in args.dataset_dir.lower():
        file_name = "valset_iv_capai.csv"
    elif 'mimic4'in args.dataset_dir.lower():
        file_name = "valset_iv_mimic4.csv"
    with open(os.path.abspath(os.path.join(os.path.dirname(__file__), "resources/" + file_name)), 'r') as valset_file:
        for line in valset_file:
            x, y = line.split(',')
            if int(y) == 1:
                val_patients.add(x)

    # Read the original training dataset listfile
    with open(os.path.join(args.dataset_dir, 'train/listfile.csv')) as listfile:
        lines = listfile.readlines()
        header = lines[0]  # Preserve column headers
        lines = lines[1:]  # Get data rows

    # Split dataset lines into training and validation sets based on patient IDs
    # Patient ID is extracted from filename (everything before first underscore)
    train_lines = [x for x in lines if x[:x.find("_")] not in val_patients]
    val_lines = [x for x in lines if x[:x.find("_")] in val_patients]
    
    # Verify that no data was lost during the split
    assert len(train_lines) + len(val_lines) == len(lines)

    # Write training set listfile
    with open(os.path.join(args.dataset_dir, 'train_listfile.csv'), 'w') as train_listfile:
        train_listfile.write(header)
        for line in train_lines:
            train_listfile.write(line)

    # Write validation set listfile
    with open(os.path.join(args.dataset_dir, 'val_listfile.csv'), 'w') as val_listfile:
        val_listfile.write(header)
        for line in val_lines:
            val_listfile.write(line)

    # Create backup copy of test dataset listfile in main directory
    shutil.copy(os.path.join(args.dataset_dir, 'test/listfile.csv'),
                os.path.join(args.dataset_dir, 'test_listfile.csv'))
    

if __name__ == '__main__':
    main()
"""
Reviewed on Tue October 21 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

The code splits the whole dataset into training and testing sets located within the directory containing patient folders. 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os
import shutil
import argparse


def move_to_partition(args, patients, partition):
    """
    Moves patient directories into specified partition folder for dataset organization.
    
    Used to organize patient data into train/validation/test splits by moving
    patient directories from the root subjects folder into partition-specific
    subdirectories.
    
    Args:
        args: Object containing subjects_root_path attribute
        patients (list): List of patient directory names to move
        partition (str): Partition name (e.g., 'train', 'val', 'test')
        
    Raises:
        FileNotFoundError: If patient directory doesn't exist
        OSError: If directory creation or move operations fail
        ValueError: If patients list is empty or invalid
        
    Example:
        move_to_partition(args, ['123', '456'], 'train')
        # Moves subjects/123/ → subjects/train/123/
        # Moves subjects/456/ → subjects/train/456/

    Reviewer:
        Samer A. Mohamed
    """
    # Input validation
    if not patients:
        raise ValueError("Patients list cannot be empty")
    
    if not partition or not isinstance(partition, str):
        raise ValueError("Partition must be a non-empty string")
    
    partition_path = os.path.join(args.subjects_root_path, partition)
    
    try:
        # Create partition directory if it doesn't exist
        os.makedirs(partition_path, exist_ok=True)
        
        moved_count = 0
        for patient in patients:
            src = os.path.join(args.subjects_root_path, patient)
            dest = os.path.join(partition_path, patient)
            
            # Validate source exists
            if not os.path.exists(src):
                raise FileNotFoundError(f"Patient directory not found: {src}")
            
            # Check if destination already exists (shouldn't happen with proper splits)
            if os.path.exists(dest):
                print(f"Warning: Destination already exists, skipping: {dest}")
                continue
                
            # Move patient directory
            shutil.move(src, dest)
            moved_count += 1
            
        print(f"Successfully moved {moved_count} patients to {partition} partition")
        
    except OSError as e:
        raise OSError(f"Failed to move patients to {partition} partition: {e}")


def main():
    """
    Main Script
    """
    # Create command-line argument parser for data splitting script
    parser = argparse.ArgumentParser(description='Split data into train and test sets.')
    # Define required argument: path to directory containing patient sub-directories
    parser.add_argument('subjects_root_path', type=str, help='Directory containing subject sub-directories.')
    # Parse command-line arguments, ignoring any unrecognized arguments
    args, _ = parser.parse_known_args()

    # Initialize empty set to store test patient IDs
    test_set = set()

    # Load predefined test set from CSV file
    # File is located in ../resources relative to current script location
    if 'capai' in args.subjects_root_path.lower():
        file_name = "testset_iv_capai.csv"
    elif 'mimic4'in args.subjects_root_path.lower():
        file_name = "testset_iv_mimic4.csv"
    with open(os.path.join(os.path.dirname(__file__), "resources/" + file_name), "r") as test_set_file:
        # Read each line in the test set file
        for line in test_set_file:
            # Split CSV line into patient ID and inclusion flag
            x, y = line.split(',')
            # If inclusion flag is 1, add patient to test set
            if int(y) == 1:
                test_set.add(x)

    # Get list of all folders in subjects directory
    folders = os.listdir(args.subjects_root_path)
    # Filter to keep only folders with numeric names (patient IDs)
    folders = list((filter(str.isdigit, folders)))

    # Split patients into train and test sets based on predefined test set
    # Train patients: those NOT in the predefined test set
    train_patients = [x for x in folders if x not in test_set]
    # Test patients: those IN the predefined test set  
    test_patients = [x for x in folders if x in test_set]

    # Critical validation: Ensure no patient appears in both train and test sets
    # This prevents data leakage and ensures clean dataset splits
    assert len(set(train_patients) & set(test_patients)) == 0

    # Move train patients to 'train' partition directory
    move_to_partition(args, train_patients, "train")
    # Move test patients to 'test' partition directory  
    move_to_partition(args, test_patients, "test")


if __name__ == '__main__':
    main()

"""
Reviewed on Sunday November 30 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

The code extracts training and testing datasets for deterioration prediction task. 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os
import argparse
import pandas as pd
import random
random.seed(49297)
from tqdm import tqdm


def process_partition(args, partition, eps=1e-6, n_hours=4):
    """
    Processes a dataset partition (train/test) to create filtered time-series data
    for deterioration prediction using at least n_hours of patient ICU stay.
    
    For each patient, this function:
    1. Checks if ICU length of stay meets minimum requirement (default: 4 hours)
    2. Extracts deterioration labels, hospital and ICU stay identifiers
    3. Creates standardized output files for machine learning training
    
    Args:
        args: Command line arguments containing:
            - root_path: Input directory containing raw data partitions
            - output_path: Output directory for processed data
        partition: Dataset partition to process ('train' or 'test')
        eps: Tolerance for floating-point comparisons (default: 1e-6)
        n_hours: Minimum required length of ICU stay in hours (default: 4)
    
    Outputs:
        - Filtered time-series CSV files in output_dir
        - listfile.csv containing metadata and labels for all processed samples

    Reviewer:
        Samer A. Mohamed
    """
    
    # Create output directory for this partition if it doesn't exist
    output_dir = os.path.join(args.output_path, partition)
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    # List to store processed sample metadata: (filename, Icustay, Hospstay, Previous, Ethnicity, Gender, Age, Insurance, Language, Status, Deterioration)
    xy_pairs = []
    
    # Get list of patient folders (filtered to only numeric directory names)
    patients = list(filter(str.isdigit, os.listdir(os.path.join(args.root_path, partition))))
    
    # Process each patient in the partition
    for patient in tqdm(patients, desc='Iterating over patients in {} for deterioration task'.format(partition)):
        patient_folder = os.path.join(args.root_path, partition, patient)
        
        # Find all time-series files for this patient (files containing "timeseries" in name)
        patient_ts_files = list(filter(lambda x: x.find("timeseries") != -1, os.listdir(patient_folder)))

        # Process each time-series file for the current patient
        for ts_filename in patient_ts_files:
            with open(os.path.join(patient_folder, ts_filename)) as tsfile:
                # Get corresponding label file name by removing "_timeseries" from filename
                lb_filename = ts_filename.replace("_timeseries", "")
                label_df = pd.read_csv(os.path.join(patient_folder, lb_filename))

                # Skip empty label files
                if label_df.shape[0] == 0:
                    continue
                    
                # Extract ICU and hospital stay identifier and mortality label
                icustay = label_df['Icustay'].iloc[0]
                hospstay = label_df['Hospstay'].iloc[0]
                previous = label_df['Previous'].iloc[0]
                ethnicity = label_df['Ethnicity'].iloc[0]
                gender = label_df['Gender'].iloc[0]
                age = label_df['Age'].iloc[0]
                insurance = label_df['Insurance'].iloc[0]
                language = label_df['Language'].iloc[0]
                status = label_df['Status'].iloc[0]
                deterioration = int(label_df.iloc[0]["Deterioration"])
                
                # Calculate length of ICU stay in hours (convert from days)
                los = 24.0 * label_df.iloc[0]['Length of ICU Stay']  # in hours
                
                # Skip patients with missing length of stay
                if pd.isnull(los):
                    print("\n\t(length of ICU stay is missing)", patient, ts_filename)
                    continue

                # Filter: Only include patients with ICU length of stay >= n_hours
                if los < n_hours - eps:
                    continue

                # Read and process time-series data
                ts_lines = tsfile.readlines()
                header = ts_lines[0]  # Preserve column headers
                ts_lines = ts_lines[1:]  # Skip header line
                
                # Extract timestamps from each line (first column)
                event_times = [float(line.split(',')[0]) for line in ts_lines]

                # Include time-series events of ICU stay as a subset of hospital stay
                ts_lines = [line for (line, t) in zip(ts_lines, event_times)]

                # Skip if no measurements remain after time filtering
                if len(ts_lines) == 0:
                    print("\n\t(no events in ICU) ", patient, ts_filename)
                    continue

                # Write filtered time-series data to output file
                output_ts_filename = patient + "_" + ts_filename
                with open(os.path.join(output_dir, output_ts_filename), "w") as outfile:
                    outfile.write(header)
                    for line in ts_lines:
                        outfile.write(line)

                # Store sample metadata for listfile
                xy_pairs.append((output_ts_filename, icustay, hospstay, previous, ethnicity, gender, age, 
                insurance, language, status, deterioration))

    # Print processing statistics
    print("Number of created samples:", len(xy_pairs))
    
    # Shuffle training data for better learning, keep test data sorted for reproducibility
    if partition == "train":
        random.shuffle(xy_pairs)
    if partition == "test":
        xy_pairs = sorted(xy_pairs)

    # Create listfile.csv containing all sample metadata and labels
    with open(os.path.join(output_dir, "listfile.csv"), "w") as listfile:
        listfile.write('episode_file,period_length,stay_id,hadm_id,prev_admit,race,gender,age,insurance,language,status,y_true\n')
        for (x, icustay, hospstay, previous, ethnicity, gender, age, 
                insurance, language, status, y) in xy_pairs:
            listfile.write('{},0,{},{},{},{},{},{},{},{},{},{:d}\n'.format(x, icustay, hospstay, previous, ethnicity, gender, age, 
                insurance, language, status, y))


def main():
    """
    Main Script
    """
    # Create command-line argument parser for data splitting script
    parser = argparse.ArgumentParser(description="Create data for deterioration prediction task.")
    # Root path: patients' directory
    parser.add_argument('root_path', type=str, help="Path to root folder containing train and test sets.")
    # Output path: directory to store training and testing datasets for machine learning
    parser.add_argument('output_path', type=str, help="Directory where the created data should be stored.")
    args, _ = parser.parse_known_args()

    # Create the output directory if it's not already there
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    # Run the code for training and testing partitions
    process_partition(args, "test")
    process_partition(args, "train")


if __name__ == '__main__':
    main()

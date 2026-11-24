"""
Reviewed on Wed October 22 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

The code extracts training and testing datasets for mortality, deterioration, and length of stay prediction/regression tasks. 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os
import argparse
import numpy as np
import pandas as pd
import random
random.seed(49297)
from tqdm import tqdm


def process_partition(args, partition, shortest_length=0.0, eps=1e-6, n_hours=4):
    """
    Processes a dataset partition to create time-series samples for mortality, deterioration and remaining 
    length of stay prediction using dynamic sampling throughout each patient's ICU stay.
    
    For each patient, this function:
    1. Reads patient time-series data and metadata
    2. Samples prediction points throughout the ICU stay at regular intervals
    3. Calculates remaining length of stay for each prediction point, and adds mortality and deterioration labels
    4. Creates multiple training samples from each patient stay at different time points
    
    Args:
        args: Command line arguments containing:
            - root_path: Input directory containing raw data partitions
            - output_path: Output directory for processed data
        partition: Dataset partition to process ('train' or 'test')
        shortest_length: Minimum time from ICU admission for first prediction point (default: 0.0)
        eps: Tolerance for floating-point comparisons (default: 1e-6)
        n_hours: Minimum required length of ICU stay in hours (default: 4)
    
    Outputs:
        - Time-series CSV files in output_dir
        - listfile.csv containing samples with prediction times and labels

    Reviewer:
        Samer A. Mohamed
    """
    
    # Create output directory for this partition if it doesn't exist
    output_dir = os.path.join(args.output_path, partition)
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    # List to store processed samples: (filename, Icustay, Hospstay, Previous, Ethnicity, Gender, Age, Insurance, Language, Status, Mortality, Detrioration, Remaining_LOS)
    xty_triples = []
    
    # Get list of patient folders (filtered to only numeric directory names)
    patients = list(filter(str.isdigit, os.listdir(os.path.join(args.root_path, partition))))
    
    # Process each patient in the partition
    for patient in tqdm(patients, desc='Iterating over patients in {} for prediction tasks'.format(partition)):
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
                    print("\n\t(empty label file)", patient, ts_filename)
                    continue
                    
                # Extract Hospital and ICU stay identifier
                icustay = label_df['Icustay'].iloc[0]
                hospstay = label_df['Hospstay'].iloc[0]
                previous = label_df['Previous'].iloc[0]
                ethnicity = label_df['Ethnicity'].iloc[0]
                gender = label_df['Gender'].iloc[0]
                age = label_df['Age'].iloc[0]
                insurance = label_df['Insurance'].iloc[0]
                language = label_df['Language'].iloc[0]
                status = label_df['Status'].iloc[0]
                mortality = int(label_df.iloc[0]["Mortality"])
                mortality_post = int(label_df.iloc[0]["Mortality_post"])
                
                # Calculate hospital/ICU length of stay in hours (convert from days)
                los_hosp = 24.0 * label_df.iloc[0]['Length of Hosp Stay']  # in hours
                los_icu = 24.0 * label_df.iloc[0]['Length of ICU Stay']    # in hours
                
                # Skip patients with missing lengths of stay
                if pd.isnull(los_hosp) or pd.isnull(los_icu):
                    print("\n\t(length of stay is missing)", patient, ts_filename)
                    continue

                # Filter: Only include patients with ICU length of stay >= n_hours
                if los_icu < n_hours - eps:
                    continue

                # Read and process time-series data
                ts_lines = tsfile.readlines()
                header = ts_lines[0]  # Preserve column headers
                ts_lines = ts_lines[1:]  # Skip header line
                
                # Extract timestamps from each line (first column)
                event_times = [float(line.split(',')[0]) for line in ts_lines]

                # Filter time-series events to only include those within the hospital stay duration
                ts_lines = [line for (line, t) in zip(ts_lines, event_times)
                            if -eps < t < los_hosp + eps]
                event_times = [t for t in event_times
                               if -eps < t < los_hosp + eps]

                # Skip if no measurements remain after time filtering
                if len(ts_lines) == 0:
                    print("\n\t(no events in stay) ", patient, ts_filename)
                    continue

                # Generate prediction time points throughout the ICU stay
                sample_times = event_times
                
                # Filter prediction points: must be after shortest_length and first measurement
                sample_times = list(filter(lambda x: x >= shortest_length, sample_times))

                # Write filtered time-series data to output file (only once per patient-stay)
                output_ts_filename = patient + "_" + ts_filename
                with open(os.path.join(output_dir, output_ts_filename), "w") as outfile:
                    outfile.write(header)
                    for line in ts_lines:
                        outfile.write(line)

                # Create samples for each prediction time point with mortality, deterioration and remaining LOS as labels
                for t in sample_times:
                    # Calculate remaining length of stay from prediction time
                    remaining_los = los_hosp - t
                    xty_triples.append((output_ts_filename, t, patient, icustay, hospstay, previous, ethnicity, gender, age,
                        insurance, language, status, mortality, mortality_post, remaining_los))

    # Print processing statistics
    print("Number of created samples:", len(xty_triples))
    
    # Shuffle training data for better learning, keep test data sorted for reproducibility
    if partition == "train":
        random.shuffle(xty_triples)
    if partition == "test":
        xty_triples = sorted(xty_triples)

    # Create listfile.csv containing all sample metadata and prediction labels
    with open(os.path.join(output_dir, "listfile.csv"), "w") as listfile:

        listfile.write(
            'episode_file,timer,sub_id,stay_id,hadm_id,prev_admit,race,gender,age,'
            'insurance,language,status,y_m,y_m_p,y_los\n'
        )

        for (x, t, patient, icustay, hospstay, previous, ethnicity, gender, age,
            insurance, language, status, mortality, mortality_post,
            remaining_los) in xty_triples:

            listfile.write(
                '{},{:.6f},{},{},{},{},{},{},{},{},{},{},{:d},{:d},{:.6f}\n'.format(
                    x, t, patient, icustay, hospstay, previous, ethnicity, gender, age,
                    insurance, language, status, mortality, mortality_post,
                    remaining_los
                )
            )

def main():
    """
    Main Script
    """
    # Create command-line argument parser for data splitting script
    parser = argparse.ArgumentParser(description="Create data for mortality, deterioration and length of stay prediction tasks.")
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
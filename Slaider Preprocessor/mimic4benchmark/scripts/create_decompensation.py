"""
Reviewed on Wed October 22 2025

Description:

The code extracts training and testing datasets for decompensation task. 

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
from datetime import datetime
import random
random.seed(49297)
from tqdm import tqdm


def process_partition(args, partition, sample_rate=1.0, shortest_length=4.0,
                      eps=1e-6, future_time_interval=24.0):
    """
    Processes a dataset partition to create time-series samples for "decompensation prediction" or "24-hour mortality prediction"
    using dynamic sampling throughout each patient's ICU stay.
    
    For each patient, this function:
    1. Reads patient stays and time-series data
    2. Samples prediction points throughout the ICU stay at regular intervals
    3. Determines mortality risk based on whether death occurs within future_time_interval
    4. Creates multiple training samples from each patient stay at different time points
    
    Args:
        args: Command line arguments containing:
            - root_path: Input directory containing raw data partitions
            - output_path: Output directory for processed data
        partition: Dataset partition to process ('train', 'val', or 'test')
        sample_rate: Time interval in hours between prediction points (default: 1.0)
        shortest_length: Minimum time from ICU admission for first prediction point (default: 4.0)
        eps: Tolerance for floating-point comparisons (default: 1e-6)
        future_time_interval: Time window for mortality prediction in hours (default: 24.0)
    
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

    # List to store processed samples: (filename, prediction_time, icustay_id, mortality_label)
    xty_triples = []
    
    # Get list of patient folders (filtered to only numeric directory names)
    patients = list(filter(str.isdigit, os.listdir(os.path.join(args.root_path, partition))))
    
    # Process each patient in the partition
    for patient in tqdm(patients, desc='Iterating over patients in {} for decompensation task'.format(partition)):
        patient_folder = os.path.join(args.root_path, partition, patient)
        
        # Find all time-series files for this patient
        patient_ts_files = list(filter(lambda x: x.find("timeseries") != -1, os.listdir(patient_folder)))
        
        # Read patient stays metadata
        stays_df = pd.read_csv(os.path.join(patient_folder, "stays.csv"))

        # Process each time-series file for the current patient
        for ts_filename in patient_ts_files:
            with open(os.path.join(patient_folder, ts_filename)) as tsfile:
                # Get corresponding label file name
                lb_filename = ts_filename.replace("_timeseries", "")
                label_df = pd.read_csv(os.path.join(patient_folder, lb_filename))

                # Skip empty label files
                if label_df.shape[0] == 0:
                    continue

                # Extract mortality label and length of stay
                mortality = int(label_df.iloc[0]["Mortality"])
                los = 24.0 * label_df.iloc[0]['Length of Stay']  # in hours
                
                # Skip patients with missing length of stay
                if pd.isnull(los):
                    print("(length of stay is missing)", patient, ts_filename)
                    continue
                
                # Get stay metadata for death time calculation
                stay = stays_df[stays_df.stay_id == label_df.iloc[0]['Icustay']]
                icustay = label_df['Icustay'].iloc[0]

                # Calculate time from ICU admission to death (if applicable)
                deathtime = stay['deathtime'].iloc[0]
                intime = stay['intime'].iloc[0]
                if pd.isnull(deathtime):
                    lived_time = 1e18  # Large number for patients who survived
                else:
                    lived_time = (datetime.strptime(deathtime, "%Y-%m-%d %H:%M:%S") -
                                  datetime.strptime(intime, "%Y-%m-%d %H:%M:%S")).total_seconds() / 3600.0

                # Read and filter time-series data to ICU stay duration
                ts_lines = tsfile.readlines()
                header = ts_lines[0]  # Preserve column headers
                ts_lines = ts_lines[1:]  # Skip header line
                
                # Extract timestamps and filter to ICU stay period
                event_times = [float(line.split(',')[0]) for line in ts_lines]
                ts_lines = [line for (line, t) in zip(ts_lines, event_times)
                            if -eps < t < los + eps]
                event_times = [t for t in event_times
                               if -eps < t < los + eps]

                # Skip if no measurements in ICU stay
                if len(ts_lines) == 0:
                    print("(no events in ICU) ", patient, ts_filename)
                    continue

                # Generate prediction time points throughout the ICU stay
                sample_times = np.arange(0.0, min(los, lived_time) + eps, sample_rate)
                
                # Filter prediction points: must be after shortest_length and first measurement
                sample_times = list(filter(lambda x: x > shortest_length, sample_times))
                sample_times = list(filter(lambda x: x > event_times[0], sample_times))

                # Write filtered time-series data to output file (only once per patient-stay)
                output_ts_filename = patient + "_" + ts_filename
                with open(os.path.join(output_dir, output_ts_filename), "w") as outfile:
                    outfile.write(header)
                    for line in ts_lines:
                        outfile.write(line)

                # Create samples for each prediction time point
                for t in sample_times:
                    # Determine mortality label: 1 if death occurs within future_time_interval, else 0
                    if mortality == 0:
                        cur_mortality = 0  # Patient survived entire stay
                    else:
                        cur_mortality = int(lived_time - t < future_time_interval)
                    
                    xty_triples.append((output_ts_filename, t, icustay, cur_mortality))

    # Print processing statistics
    print("Number of created samples:", len(xty_triples))
    
    # Shuffle training data, keep test data sorted for reproducibility
    if partition == "train":
        random.shuffle(xty_triples)
    if partition == "test":
        xty_triples = sorted(xty_triples)

    # Create listfile.csv containing all sample metadata with prediction times
    with open(os.path.join(output_dir, "listfile.csv"), "w") as listfile:
        listfile.write('stay,period_length,stay_id,y_true\n')
        for (x, t, icustay, y) in xty_triples:
            listfile.write('{},{:.6f},{},{:d}\n'.format(x, t, icustay, y))


def main():
    """
    Main Script
    """
    # Create command-line argument parser for data splitting script
    parser = argparse.ArgumentParser(description="Create data for decompensation prediction task.")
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

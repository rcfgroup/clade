"""
Reviewed on Wed October 22 2025

Description:

The code extracts training and testing datasets for the phenotyping classification task. 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os
import argparse
import pandas as pd
import yaml
import random
random.seed(49297)
from tqdm import tqdm


def process_partition(args, definitions, code_to_group, id_to_group, group_to_id,
                      partition, eps=1e-6):
    """
    Processes a dataset partition to create time-series samples for multi-label diagnosis prediction
    using ICD code groupings and benchmark definitions.
    
    For each patient, this function:
    1. Reads patient time-series data and diagnosis information
    2. Maps ICD codes to diagnosis groups using provided mappings
    3. Filters diagnoses based on benchmark inclusion criteria
    4. Creates multi-label samples for diagnosis prediction tasks
    
    Args:
        args: Command line arguments containing:
            - root_path: Input directory containing raw data partitions
            - output_path: Output directory for processed data
        definitions: Dictionary containing diagnosis group definitions and benchmark flags
        code_to_group: Mapping from ICD codes to diagnosis groups
        id_to_group: Mapping from group IDs to group names
        group_to_id: Mapping from group names to group IDs
        partition: Dataset partition to process ('train', 'val', or 'test')
        eps: Tolerance for floating-point comparisons (default: 1e-6)
    
    Outputs:
        - Time-series CSV files in output_dir
        - listfile.csv containing samples with multi-label diagnosis annotations

    Reviewer:
        Samer A. Mohamed
    """
    
    # Create output directory for this partition if it doesn't exist
    output_dir = os.path.join(args.output_path, partition)
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)

    # List to store processed samples: (filename, los, stay_id, diagnosis_labels)
    xty_triples = []
    
    # Get list of patient folders (filtered to only numeric directory names)
    patients = list(filter(str.isdigit, os.listdir(os.path.join(args.root_path, partition))))
    
    # Process each patient in the partition
    for patient in tqdm(patients, desc='Iterating over patients in {} for phenotyping task'.format(partition)):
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

                # Calculate length of stay in hours (convert from days)
                los = 24.0 * label_df.iloc[0]['Length of Stay']  # in hours
                
                # Skip patients with missing length of stay
                if pd.isnull(los):
                    print("\n\t(length of stay is missing)", patient, ts_filename)
                    continue

                # Read and process time-series data
                ts_lines = tsfile.readlines()
                header = ts_lines[0]  # Preserve column headers
                ts_lines = ts_lines[1:]  # Skip header line
                
                # Extract timestamps from each line (first column)
                event_times = [float(line.split(',')[0]) for line in ts_lines]

                # Filter time-series events to only include those within the ICU stay duration
                ts_lines = [line for (line, t) in zip(ts_lines, event_times)
                            if -eps < t < los + eps]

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

                # Initialize multi-label vector with zeros for all diagnosis groups
                cur_labels = [0 for i in range(len(id_to_group))]

                # Extract ICU stay identifier and read diagnosis data
                icustay = label_df['Icustay'].iloc[0]
                diagnoses_df = pd.read_csv(os.path.join(patient_folder, "diagnoses.csv"),
                                           dtype={"icd_code": str})
                # Filter diagnoses for current ICU stay
                diagnoses_df = diagnoses_df[diagnoses_df.stay_id == icustay]
                
                # Process each diagnosis to populate multi-label vector
                for index, row in diagnoses_df.iterrows():
                    if row['USE_IN_BENCHMARK']:
                        code = row['icd_code']
                        if code in code_to_group:
                            # Map ICD code to diagnosis group and set corresponding label if the code exists in the mapping file
                            group = code_to_group[code]
                            group_id = group_to_id[group]
                            cur_labels[group_id] = 1
                        #else:
                        #    print(f'{code} code not found')    
                
                # Filter labels to only include diagnosis groups marked for benchmark use
                cur_labels = [x for (i, x) in enumerate(cur_labels)
                              if definitions[id_to_group[i]]['use_in_benchmark']]

                # Store sample with multi-label diagnosis annotations
                xty_triples.append((output_ts_filename, los, icustay, cur_labels))
    

    # Print processing statistics
    #print("Number of created samples:", len(xty_triples))
    
    # Shuffle training data for better learning
    if partition == "train":
        random.shuffle(xty_triples)
    if partition == "test": 
        xty_triples = sorted(xty_triples)

    # Create header with diagnosis group names included in benchmark
    codes_in_benchmark = [x for x in id_to_group
                          if definitions[x]['use_in_benchmark']]

    listfile_header = "stay,period_length,stay_id," + ",".join(codes_in_benchmark)
    
    # Create listfile.csv with multi-label diagnosis annotations
    with open(os.path.join(output_dir, "listfile.csv"), "w") as listfile:
        listfile.write(listfile_header + "\n")
        for (x, t, stay_id, y) in xty_triples:
            labels = ','.join(map(str, y))
            listfile.write('{},{:.6f},{},{}\n'.format(x, t, stay_id, labels))


def main():
    """
    Main function for creating phenotype classification dataset from ICU patient data.
    
    This function:
    1. Parses command line arguments for input and output paths
    2. Loads phenotype definitions from YAML configuration file
    3. Builds mappings between ICD codes and phenotype groups
    4. Processes both training and test partitions of the dataset
    
    The script creates a multi-label classification dataset where each patient
    can be associated with multiple phenotype groups based on their ICD diagnoses.
    """
    
    # Set up command line argument parser
    parser = argparse.ArgumentParser(description="Create data for phenotype classification task.")
    parser.add_argument('root_path', type=str, help="Path to root folder containing train and test sets.")
    parser.add_argument('output_path', type=str, help="Directory where the created data should be stored.")
    parser.add_argument('--phenotype_definitions', '-p', type=str,
                        default=os.path.abspath(os.path.join(os.path.dirname(__file__), '../resources/icd_9_10_definitions_2.yaml')),
                        help='YAML file with phenotype definitions.')
    args, _ = parser.parse_known_args()

    # Load phenotype definitions from YAML file
    with open(args.phenotype_definitions) as definitions_file:
        definitions = yaml.load(definitions_file, Loader=yaml.SafeLoader)

    # Build mapping from individual ICD codes to phenotype groups
    code_to_group = {}
    
    # Populate the ICD code to phenotype group mapping
    for group in definitions:
        codes = definitions[group]['codes']
        for code in codes:
            if code not in code_to_group:
                # Add new code to group mapping
                code_to_group[code] = group
            else:
                # Ensure code consistency - same code should not map to different groups
                #print(f'code, {code}')
                assert code_to_group[code] == group

    # Create bidirectional mappings between group names and numeric IDs
    id_to_group = sorted(definitions.keys())  # Ordered list of group names
    group_to_id = dict((x, i) for (i, x) in enumerate(id_to_group))  # Group name to ID mapping

    # Create output directory if it doesn't exist
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    # Process test and training partitions to create phenotype classification dataset
    process_partition(args, definitions, code_to_group, id_to_group, group_to_id, "test")
    process_partition(args, definitions, code_to_group, id_to_group, group_to_id, "train")


if __name__ == '__main__':
    main()

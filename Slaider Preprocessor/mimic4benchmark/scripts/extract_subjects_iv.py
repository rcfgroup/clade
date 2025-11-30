"""
Reviewed on Sun October 19 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

This code extracts subject data from raw MIMIC-IV dataset files and converts it into a usable format.

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import argparse
import yaml
from mimic4benchmark.mimic4csv import *
from mimic4benchmark.preprocessing import add_hcup_ccs_2015_groups, make_phenotype_label_matrix
from mimic4benchmark.util import dataframe_from_csv
import numpy as np

"""
Define Shell Script Arguments
"""

# Create the main command-line argument parser with description
parser = argparse.ArgumentParser(description='Extract per-subject data from MIMIC-IV CSV files.')

# Required positional arguments - must be provided by user
parser.add_argument('mimic4_path', type=str, 
                   help='Root directory containing raw MIMIC-IV CSV files.')
parser.add_argument('output_path', type=str, 
                   help='Directory where processed per-subject data will be written.')

# Optional arguments with default values
parser.add_argument('--event_tables', '-e', type=str, nargs='+',
                   default=['icu/outputevents.csv', 'icu/chartevents.csv', 'hosp/labevents.csv'],
                   help='Clinical event tables to process. Can specify multiple tables.')

# File path arguments with default locations relative to script
parser.add_argument('--phenotype_definitions', '-p', type=str,
                   default=os.path.abspath(os.path.join(os.path.dirname(__file__), '../resources/hcup_ccs_2015_definitions.yaml')),
                   help='YAML file containing phenotype definitions and ICD code mappings.')

parser.add_argument('--itemids_file', '-i', type=str,
                   default=os.path.join(os.path.dirname(__file__), '../resources/itemid_to_variable_map.csv'),
                   help='CSV file mapping ITEMIDs to standardized variable names.')

# Parse arguments, ignoring any unrecognized options (useful for integration)
args, _ = parser.parse_known_args()

"""
Create Output Directory
"""

try:
    os.makedirs(args.output_path)
except:
    pass

"""
Read and Preprocess Raw Files to produce stays csv file
"""

# Read the patients' table
patients = read_patients_table(f'{args.mimic4_path}/hosp/patients.csv')

# Read the admissions' table
admits = read_admissions_table(f'{args.mimic4_path}/hosp/admissions.csv')

# Read the ICU stays table
stays = read_icustays_table(f'{args.mimic4_path}/icu/icustays.csv')

# Merge the data from ICU stay and hospital admission tables, given same patient and same hospital admission ID for each merged row
stays = merge_on_subject_admission(stays, admits)

# Merge the data from the last step with the data from the patients' table, given same patient ID for each merged row
stays = merge_on_subject(stays, patients)

# Filter the stays to obtain only those associated with hospital stays not exceeding a threshold
stays = filter_hosp_stay_duration(stays, min_duration_hrs=4, max_duration_days=10)

# Filter the stays s.t. each hosptial admission has at least 1 stay (remove all admissions with less than one stay)
stays = filter_admissions_on_nb_icustays(stays, max_nb_stays=np.inf)

# Filter stays records based on patient age (>=min age - <=max age)
stays = filter_icustays_on_age(stays)

# Identify patients who died in ICU (or 30 days after) and those who did not by assigning a mortality label (true or false)
stays = add_inunit_mortality_to_icustays(stays, post_duration=30)

# Identify patients who died in Hospital and those who did not by assigning another mortality label (true or false)
stays = add_inhospital_mortality_to_icustays(stays, post_duration=30)

"""
Read and Preprocess diagnosis Files to produce diagnoses csv files and phenotype label matrix
"""

# Read diagnosis descriptions and the diagnoses table
diagnoses = read_icd_diagnoses_table(f'{args.mimic4_path}/hosp/d_icd_diagnoses.csv', f'{args.mimic4_path}/hosp/diagnoses_icd.csv')

# Filter the stays based on respiratory/pneumonia-related ICD codes
stays = create_respiratory_diagnoses(stays, diagnoses)

# Write train/test split to resources
split_df = temporal_train_test_split(stays)
split_df[['subject_id', 'val_or_not']].to_csv(os.path.join(os.path.dirname(__file__), '../resources', 'valset_iv.csv'), header=False, index=False)
split_df[['subject_id', 'test_or_not']].to_csv(os.path.join(os.path.dirname(__file__), '../resources', 'testset_iv.csv'), header=False, index=False)

# Save stays
stays.to_csv(os.path.join(args.output_path, 'all_stays.csv'), index=False)

"""
Subject-based data extraction
"""

# Unique subject IDs 
subjects = stays.subject_id.unique()

# Break up stays by subject in a subject-specific folder
break_up_stays_by_subject(stays, args.output_path, subjects=subjects)

# Select items to keep from external file in resources (only those related to common respiratory measurements)
items_to_keep = set([618, 220210, 3603, 224689, 614, 651, 224422, 615, 224690, 51, 220050, 225309, 6701, 455, 220179, 3313, 3315, 442, 3317, 3323, 3321, 224167, 227243, 
    8368, 220051, 225310, 8555, 8441, 220180, 8502, 8440, 8503, 8504, 8507, 8506, 224643, 211, 220045, 3655, 677, 676, 223762, 3654, 678, 223761, 679, 834, 50817, 
    8498, 220227, 646, 220277, 198, 226707, 226730, 1394, 763, 224639, 226512, 3580, 3693, 3581, 226531, 3582])

# Save the clinical events per patient in the subject-specific folder
for table in args.event_tables:
    table_path = os.path.join(f'{args.mimic4_path}', table) 
    read_events_table_and_break_up_by_subject(table_path, args.output_path, items_to_keep=items_to_keep,
                                              subjects_to_keep=subjects)
"""
Reviewed on Sun October 19 2025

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

#if args.verbose:

# Filter to get patients who spent their entire ICU stay in a single unit
stays = remove_icustays_with_transfers(stays)

# Merge the data from ICU stay and hospital admission tables, given same patient and same hospital admission ID for each merged row
stays = merge_on_subject_admission(stays, admits)

# Merge the data from the last step with the data from the patients' table, given same patient ID for each merged row
stays = merge_on_subject(stays, patients)

# Filter the stays s.t. each hosptial admission has 1 stay (remove all admissions with more than one stay)
stays = filter_admissions_on_nb_icustays(stays)

# Adjust patients' age in ICU stays to avoid unrealistic recorded ages
stays = add_age_to_icustays(stays)

# Identify patients who died in ICU and those who did not by assigning a mortality label (true or false)
stays = add_inunit_mortality_to_icustays(stays)

# Identify patients who died in Hospital and those who did not by assigning another mortality label (true or false)
stays = add_inhospital_mortality_to_icustays(stays)

# Filter stays records based on patient age (>=min age - <=max age)
stays = filter_icustays_on_age(stays)

# Save stays
stays.to_csv(os.path.join(args.output_path, 'all_stays.csv'), index=False)

"""
Read and Preprocess diagnosis Files to produce diagnoses csv files and phenotype label matrix
"""

# Read diagnosis descriptions and the diagnoses table
diagnoses = read_icd_diagnoses_table(f'{args.mimic4_path}/hosp/d_icd_diagnoses.csv', f'{args.mimic4_path}/hosp/diagnoses_icd.csv')

# Filter the diagnoses to include the diagnois of only stays that have been filtered earlier (based on common admission ID and patient ID)
diagnoses = filter_diagnoses_on_stays(diagnoses, stays)

# Save the diagnoses file
diagnoses.to_csv(os.path.join(args.output_path, 'all_diagnoses.csv'), index=False)

# Count the frequency of each ICD diagnosis code in the dataset and store it in a 'counts' file
count_icd_codes(diagnoses, output_path=os.path.join(args.output_path, 'diagnosis_counts.csv'))

# Map ICD diagnosis codes to HCUP CCS 2015 clinical categories and benchmark flags
with open(args.phenotype_definitions, 'r') as file:
    phenotype_defs = yaml.safe_load(file)
phenotypes = add_hcup_ccs_2015_groups(diagnoses, phenotype_defs)

# Create a binary matrix of phenotype labels for each ICU stay
make_phenotype_label_matrix(phenotypes, stays).to_csv(os.path.join(args.output_path, 'phenotype_labels.csv'),
                                                      index=False, quoting=csv.QUOTE_NONNUMERIC)

"""
Subject-based data extraction
"""

# Unique subject IDs 
subjects = stays.subject_id.unique()

# Break up stays by subject in a subject-specific folder
break_up_stays_by_subject(stays, args.output_path, subjects=subjects)

# Break up diagnoses by subject in the same subject-specific folder from the last step
break_up_diagnoses_by_subject(phenotypes, args.output_path, subjects=subjects)

# Select items to keep from external file in resources
items_to_keep = set(
    [int(itemid) for itemid in dataframe_from_csv(args.itemids_file)['ITEMID'].unique()]) if args.itemids_file else None

# Save the clinical events per patient in the subject-specific folder
for table in args.event_tables:
    table_path = os.path.join(f'{args.mimic4_path}', table) 
    read_events_table_and_break_up_by_subject(table_path, args.output_path, items_to_keep=items_to_keep,
                                              subjects_to_keep=subjects)
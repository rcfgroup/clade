"""
Developed on Sat November 29 2025

Description:

This code extracts subject data from raw CAPAI dataset files, bounds event variables and converts data into a usable format.

@developer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import argparse
from pipeline.csvParse import *
from pipeline.util import temporal_train_test_split
from pipeline.preprocessing import read_variable_ranges
import numpy as np
import json

"""
Define Shell Script Arguments
"""

# Create the main command-line argument parser with description
parser = argparse.ArgumentParser(description='Extract per-subject data from CAP-AI CSV files.')

# Required positional arguments - must be provided by user
parser.add_argument('capai_path', type=str, 
                   help='Root directory containing raw CAP-AI CSV files.')
parser.add_argument('output_path', type=str, 
                   help='Directory where processed per-subject data will be written.')
# Supply the path to the file that contains the medical variables and their characteristics
parser.add_argument('--med_config_file', type=str,
                    default=os.path.join(os.path.dirname(__file__), '../resources/normalizer_config.json'),
                    help='Json file containing the medical variables and their attributes.')
# Supply the path to the file which determines the bounds on different variable values
parser.add_argument('--reference_range_file', type=str,
                    default=os.path.join(os.path.dirname(__file__), '../resources/variable_ranges.csv'),
                    help='CSV containing reference ranges for variables.')

# Parse arguments, ignoring any unrecognized options (useful for integration)
args, _ = parser.parse_known_args()

"""
Variable Mapping and Processing
"""

# Extract mappings from the variable map file
var_range = read_variable_ranges(args.reference_range_file)                                                                 # Measurement ranges

"""
Create Output Directory
"""

try:
    os.makedirs(args.output_path)
except:
    pass

"""
Read and Preprocess Raw Files to produce admits csv file
"""

# Read events and extract actual admission timings from the events file
events = pd.read_csv(f'{args.capai_path}/20220221_eobs.csv', 
    usecols=['admission_id', 'patient_id', 'timestamp', 'rr', 'bp', 'ews', 'heart_rate', 'temperature', 'time_since_arrival_in_hosp_mins'])
timings = (events
           .groupby('admission_id')['timestamp']
           .agg(admittime='min')
           .reset_index())                                                                                                  # Timings of first measurement per stay (treated as admission time instead of administrative time stamps)
timings['admittime'] = pd.to_datetime(timings['admittime'].astype(str).str.replace('.0', ''), 
                                     errors='coerce')
timings = timings[timings['admittime'].notnull()]                                                                           # Eliminate empty timings of first measurements

# Get the time between arrival and first measurement
idx_earliest = events.groupby('admission_id')['timestamp'].idxmin()
time_since_arrival = events.loc[idx_earliest, ['admission_id', 'time_since_arrival_in_hosp_mins']].reset_index(drop=True)
time_since_arrival = time_since_arrival.rename(columns={'admission_id': 'hadm_id'})
events = events.drop('time_since_arrival_in_hosp_mins', axis=1)                                                             # Drop the extra column from events

# Read the admissions' table and filter out anomalies
admits = read_admissions_table(f'{args.capai_path}/20220221_admissions.csv')
admits = admits.drop(columns=['admittime'])                                                                                 # Delete administrative admission timing
admits = (pd.merge(admits, timings, left_on='hadm_id', right_on='admission_id', how='inner')
          .drop('admission_id', axis=1))                                                                                    # Replace with actual timings
admits = admits.dropna(subset=['subject_id', 'hadm_id'])                                                                    # Filter out records with missing subject IDs or hospital admission IDs
admits = admits.drop_duplicates()                                                                                           # Remove exact duplicates (keep one)
conflicting_admits = admits[admits.duplicated(subset=['hadm_id'], keep=False)]
admits = admits[~admits['hadm_id'].isin(conflicting_admits['hadm_id'])]                                                     # Remove all rows with conflicting stay_id (same admission id but different data)

# emsa7 el 5ara da b3deen (3shan nsara3 el test bas)
#unique_subjects = admits['subject_id'].unique()
#fast_test_subjects = unique_subjects[0:10]
#admits = admits[admits['subject_id'].isin(fast_test_subjects)] 

# Log admission statistics
print(f"  - Number of original CAP-AI patients: {admits.subject_id.unique().shape[0]}")

# Filter the admissions to obtain only those associated with hospital stays not exceeding a threshold
admits = filter_hosp_stay_duration(admits, min_duration_hrs=4, max_duration_days=10)

# Filter admission records based on patient age (>=min age - <=max age)
admits = filter_stays_on_age(admits)

# Identify patients who died in Hospital or 30-days post-discharge and those who did not by assigning another mortality_post label (true or false)
admits = add_inhospital_mortality(admits, post_duration=30, col_name='mortality_post')

# Identify patients who died in Hospital only and those who did not by assigning another mortality_inhospital label (true or false)
admits = add_inhospital_mortality(admits, post_duration=0, col_name='mortality_inhospital')

"""
Read events, add initial EWS to admits and filter out respiratory conditions
"""

# Initialize channel info dictionary
channel_info = {}
channel_info_dir = os.path.join(os.path.dirname(__file__), '../../Task Datasets/CAPAI')
if not os.path.exists(channel_info_dir):
    # Create the task directory if it doesn't exist yet
    os.makedirs(channel_info_dir, exist_ok=True)

# Preprocess events
events_SIO2 = pd.read_csv(f'{args.capai_path}/20220221_oxygen.csv', 
    usecols=['admission_id', 'patient_id', 'timestamp', 'o2_sats', 'oxygen_device'])                                        # Oxygen saturation file is separate
events[['Systolic blood pressure', 'Diastolic blood pressure']] = \
    events['bp'].str.split('/', expand=True)                                                                                # Separate blood pressure into systolic and diastolic
events = events.drop('bp', axis=1)                                                                                          # Drop the original blood pressure record (not needed)

# Remap event names
mappings = {'admission_id': 'hadm_id',
    'patient_id': 'subject_id',
    'timestamp': 'charttime',
    'rr': 'Respiratory rate',
    'heart_rate': 'Heart Rate',
    'temperature': 'Temperature', 
    'o2_sats': 'Oxygen saturation',
    'oxygen_device': 'Oxygen supplement'}
events = events.rename(columns=mappings)                                                                                    # Map column names to standard names
events_SIO2 = events_SIO2.rename(columns=mappings)                                                                          # Map column names to standard names

# Account for the date format discrepancy between the two event files
print('INFO: please wait till date parsing is complete...')
events_SIO2['charttime'] = pd.to_datetime(
    events_SIO2['charttime'], 
    format='mixed',     # Let pandas infer format for each element
    dayfirst=True,     # Assume day/month/year for ambiguous dates
)
events_SIO2['charttime'] = (
    events_SIO2['charttime'].dt.year.astype(str) + '-' +
    events_SIO2['charttime'].dt.month.astype(str).str.zfill(2) + '-' +
    events_SIO2['charttime'].dt.day.astype(str).str.zfill(2) + ' ' +
    events_SIO2['charttime'].dt.hour.astype(str).str.zfill(2) + ':' +
    events_SIO2['charttime'].dt.minute.astype(str).str.zfill(2) + ':01'                                                     # Explicit :01 seconds, since seconds are not included in the file
)

# Sort event sequences
events = events.sort_values(['hadm_id', 'charttime'])                                                                       # Sort by admission_id and timestamp first
events_SIO2 = events_SIO2.sort_values(['hadm_id', 'charttime'])                                                             # Sort by admission_id and timestamp first

# Apply bounds on variables from events
with open(args.med_config_file) as f:
    config = json.load(f)
    med_variables = [col for col in events.columns if col in config["id_to_channel"]]                                       # Medical variable columns

for col in med_variables:
    events[col] = pd.to_numeric(events[col], errors='coerce')                                                               # Convert to numeric, non-numeric become NaN
    outlier_low = var_range.loc[col, 'outlier_low']
    outlier_high = var_range.loc[col, 'outlier_high']
    events.loc[events[col] < outlier_low, col] = np.nan
    events.loc[events[col] > outlier_high, col] = np.nan                                                                    # Values outside outlier range → NaN (extreme outliers)
    valid_low = var_range.loc[col, 'valid_low']
    valid_high = var_range.loc[col, 'valid_high']
    events.loc[events[col] < valid_low, col] = valid_low
    events.loc[events[col] > valid_high, col] = valid_high                                                                  # Values outside valid range → capped at valid boundaries (implausible but kept)

events_SIO2['Oxygen saturation'] = pd.to_numeric(events_SIO2['Oxygen saturation'], errors='coerce')                         # Convert O2 saturation to numeric, non-numeric become NaN
outlier_low = var_range.loc['Oxygen saturation', 'outlier_low']
outlier_high = var_range.loc['Oxygen saturation', 'outlier_high']
events_SIO2.loc[events_SIO2['Oxygen saturation'] < outlier_low, 'Oxygen saturation'] = np.nan
events_SIO2.loc[events_SIO2['Oxygen saturation'] > outlier_high, 'Oxygen saturation'] = np.nan                              # Values outside outlier range → NaN (extreme outliers)
valid_low = var_range.loc['Oxygen saturation', 'valid_low']
valid_high = var_range.loc['Oxygen saturation', 'valid_high']
events_SIO2.loc[events_SIO2['Oxygen saturation'] < valid_low, 'Oxygen saturation'] = valid_low
events_SIO2.loc[events_SIO2['Oxygen saturation'] > valid_high, 'Oxygen saturation'] = valid_high                            # Values outside valid range → capped at valid boundaries (implausible but kept)
events_SIO2['Oxygen supplement'] = events_SIO2['Oxygen supplement'].apply(
    lambda x: np.nan if pd.isna(x) else (0 if 'air' in str(x).lower() else 1)
).astype(float)                                                                                                             # Convert oxygen supplement to binary values instead of text

# Extract initial EWS and add it to admissions
init_ews_df = (events[events['ews'].notna()]
               .groupby('hadm_id')
               .agg(init_ews=('ews', 'first'),
                    first_timestamp=('charttime', 'first'))
               .reset_index()).drop('first_timestamp', axis=1)                                                              # Group by admission_id and take the first non-null EWS
init_ews_df['init_ews'] = init_ews_df['init_ews'].astype(int)                                                               # Make sure initial EWS is integer
admits = pd.merge(admits, init_ews_df, on='hadm_id', how='inner')                                                           # Merge initial EWS measurements into the original admissions file

# Add time since arrival till first measurement to admissions
admits = pd.merge(admits, time_since_arrival, on='hadm_id', how='left')

# Filter the admissions based on respiratory/pneumonia-related ICD codes and add deterioration/cardiac arrest labels
admits = pneumonia_handler_using_admits_with_EWS(admits)

# Filter the events based on the filtered admissions
resp_hosp_admit_ids = admits['hadm_id'].unique()                                                                            # Respiratory admission IDs
events = events[events['hadm_id'].isin(resp_hosp_admit_ids)]                                                                # Associated respiratory events
events_SIO2 = events_SIO2[events_SIO2['hadm_id'].isin(resp_hosp_admit_ids)]                                                 # Associated respiratory events

# Convert events to time series by dropping duplicates
events = events.drop_duplicates(subset=['charttime', 'hadm_id'], keep='last')                                               # Handle measurement duplicates by keeping most recent value
events_SIO2 = events_SIO2.drop_duplicates(subset=['charttime', 'hadm_id'], keep='last')                                     # Handle measurement duplicates by keeping most recent value

# Add pulse pressure, oxygen saturation and oxygen availability to features
med_variables = med_variables + ['Pulse blood pressure'] + ['Oxygen saturation'] + ['Oxygen available'] + ['Oxygen supplement']
events['Pulse blood pressure'] = events['Systolic blood pressure'] - events['Diastolic blood pressure'] 

# Fill the dynamic channels in the channel info dictionary
for med_var in med_variables:
    # Check if categorical or not
    channel_info[med_var] = {'is_categorical': config['is_categorical_channel'][med_var]}
    if config['is_categorical_channel'][med_var]:
        # If categorical, place upper and lower bounds on dynamic variable
        channel_info[med_var]['categ_min'] = int(config['possible_values'][med_var][0])
        channel_info[med_var]['categ_max'] = int(config['possible_values'][med_var][-1])
    else:
        # If continuous, add None for mean and standard deviation of dynamic variable
        channel_info[med_var]['mean'] = None
        channel_info[med_var]['sigma'] = None
with open(os.path.join(channel_info_dir, 'channel_info.json'), 'w') as f:
    json.dump(channel_info, f, indent=4)

# Write train/test split to resources
split_df = temporal_train_test_split(admits)
split_df[['subject_id', 'val_or_not']].to_csv(os.path.join(os.path.dirname(__file__), '../resources', 'valset_iv_capai.csv'), header=False, index=False)
split_df[['subject_id', 'test_or_not']].to_csv(os.path.join(os.path.dirname(__file__), '../resources', 'testset_iv_capai.csv'), header=False, index=False)

# Save admissions
admits.to_csv(os.path.join(args.output_path, 'all_stays.csv'), index=False)

"""
Save files to subject-specific directories
"""

# Write events to patient-specific files
unique_subjects = events['subject_id'].unique()                                                                             # Unique subject IDs
for patient_id in tqdm(unique_subjects, 
                       desc="Saving patient events one by one", 
                       unit="patient"):
    # Create subject-specific directory
    subject_dir = os.path.join(args.output_path, str(patient_id))
    os.makedirs(subject_dir, exist_ok=True)
    
    # Define subject events file path
    events_file_path = os.path.join(subject_dir, 'events.csv')

    # Merge subject events
    merged_sub_events = pd.merge(
    events[events['subject_id']==patient_id],
    events_SIO2[events_SIO2['subject_id']==patient_id],
    on=['hadm_id','subject_id','charttime'],  # The specific column to merge on
    how='outer'                               # Outer merge: keep all rows from both
    )
    merged_sub_events = merged_sub_events.sort_values(['charttime'])                                                        # Sort by timestamp again

    # Differentiate categorical from non-categorical variables through data types
    for vital in config["is_categorical_channel"].keys():
        if vital in merged_sub_events.columns:
            if config["is_categorical_channel"][vital]:
                merged_sub_events[vital] = pd.to_numeric(merged_sub_events[vital], errors='coerce').astype('Int64')
            else:
                merged_sub_events[vital] = pd.to_numeric(merged_sub_events[vital], errors='coerce').astype(float)

    # Save episode to csv file in the patient's directory
    merged_sub_events.to_csv(events_file_path, index=False)

    # Extract stays related to this subject and arrange them
    subject_stays = admits[admits['subject_id'] == patient_id].copy()
    subject_stays = subject_stays.sort_values(by='admittime')  # Chronological order

    # Add the number of previous hospital admissions as a feature
    def count_recent_admissions(row, df):
        # Get admissions before current one
        previous = df[df['admittime'] < row['admittime']]
        # Count those within 365 days
        within_year = previous[previous['admittime'] > (row['admittime'] - pd.Timedelta(days=365))]
        return np.log1p(len(within_year))                                                                                    # Square root transformation helps with tailed data

    subject_stays['prev_admit'] = subject_stays.apply(
        lambda row: count_recent_admissions(row, subject_stays), 
        axis=1
    )

    # Save to subject's stays.csv file
    output_file = os.path.join(subject_dir, 'stays.csv')
    subject_stays.to_csv(output_file, index=False)
"""
Reviewed on Tue October 21 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

The code breaks up per-subject data into separate episodes (pertaining to ICU stays). 

Time series of events are stored in {SUBJECT_ID}/episode{#}_timeseries.csv (where # counts distinct episodes) 

Episode-level information (patient age, gender, incurance, language, marital status, ethnicity, height, weight) and outcomes (mortality, deterioration, and hospital length of stay) are stored in {SUBJECT_ID}/episode{#}.csv. 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import argparse
import os
import sys
from tqdm import tqdm
from pipeline.subject import read_stays, read_diagnoses, read_events, get_events_for_stay,\
    add_hours_elapsed_to_events
from pipeline.subject import convert_events_to_timeseries, get_first_valid_from_timeseries
from pipeline.preprocessing import read_itemid_to_variable_map, map_itemids_to_variables, clean_events, remove_outliers_for_variable, read_variable_ranges
from pipeline.preprocessing import assemble_episodic_data, get_race_codes
from pipeline.util import ClinicalDataStandardizer, calculate_mews_score, calculate_mews_for_dataframe
import numpy as np
import pandas as pd
import json

"""
Define Shell Script Arguments
"""

# Create the main command-line argument parser with description
parser = argparse.ArgumentParser(description='Extract episodes from per-subject data.')

# Supply the path to the directory that contains subject-based data
parser.add_argument('subjects_root_path', type=str, help='Directory containing subject sub-directories.')

# Supply the path to the file that maps item IDs to actual usable variables
parser.add_argument('--variable_map_file', type=str,
                    default=os.path.join(os.path.dirname(__file__), '../resources/itemid_to_variable_map.csv'),
                    help='CSV containing ITEMID-to-variable map.')

# Supply the path to the dataset statistics output text file
parser.add_argument('--dataset_stats', type=str,
                    default=os.path.join(os.path.dirname(__file__), '../resources/mimic4_stats.json'),
                    help='Json containing dataset statistics.')

# Supply the path to the file which determines the bounds on different variable values
parser.add_argument('--reference_range_file', type=str,
                    default=os.path.join(os.path.dirname(__file__), '../resources/variable_ranges.csv'),
                    help='CSV containing reference ranges for variables.')

# Supply the path to the file which determines the normalization/discretization parameters
parser.add_argument('--normalizer_config_file', type=str,
                    default=os.path.join(os.path.dirname(__file__), '../resources/normalizer_config.json'),
                    help='Json containing discretization and normalization parameters.')

# Determine the categorization system
parser.add_argument('--category_sys', type=str, default='US>Global_numeric', help='System used to categorize race, language, etc.')

# Parse arguments, ignoring any unrecognized options (useful for integration)
args, _ = parser.parse_known_args()

"""
Variable Mapping and Processing
"""

# Extract mappings from the variable map file
var_map = read_itemid_to_variable_map(args.variable_map_file)                                                          # Map item IDs in MIMIC-IV to actual test/measurement name (ex: blood test)
variables = var_map.variable.unique()                                                                                  # The list of unique variables (test/measurement names) in the mapping file
var_range = read_variable_ranges(args.reference_range_file)                                                            # Measurement ranges

"""
Creating Episode-Based Files for Patients/Subjects
"""
# Create a normalizer object
standardizer = ClinicalDataStandardizer(config_path=args.normalizer_config_file)
df_test_or_not = pd.read_csv(os.path.join(os.path.dirname(__file__), '../resources/testset_iv_mimic4.csv'), header=None, 
    names=['patient_id', 'value'])
race_codes = get_race_codes(args.category_sys)

# Create dataset statistics dictionaries
readmit_num = {'train': 0, 'test': 0}                                                                                   # Number of readmissions
sub_num = {'train': 0, 'test': 0}                                                                                       # Number of subjects
gender_num = {'train': {'male': 0, 'female': 0, 'other': 0},
'test': {'male': 0, 'female': 0, 'other': 0}}                                                                           # Number of patients in each gender category
age_num = {'train': {'<65': 0, '65-80': 0, '>80': 0},
'test': {'<65': 0, '65-80': 0, '>80': 0}}                                                                               # Number of patients in different age groups
mortality_num = {'train': 0, 'test': 0}                                                                                 # Number of mortalities
deterioration_num = {'train': 0, 'test': 0}                                                                             # Number of deterioration cases
race_num = {key: 0 for key in race_codes}                                                                               # Number of patients in each race category 
los_num = {}                                                                                                            # Number of patients in each length of stay category
measurement_stats = {'train': {'age': {'sum': 0, 'num_reads': 0}, 'los': {'sum': 0, 'num_reads': 0}},
'test': {'age': {'sum': 0, 'num_reads': 0}, 'los': {'sum': 0, 'num_reads': 0}}}                                         # This dictionary can be used to get means and variances of different vital signs

# Loop over subject directories
for subject_dir in tqdm(os.listdir(args.subjects_root_path), desc='Extracting episode-based files'):
    # Construct the path to the current subject's directory
    dn = os.path.join(args.subjects_root_path, subject_dir)

    # Test if the directory provided has a name that contains the subject's numerical code
    try:
        # Convert the subject's folder name to interger format. If it works, fine; if not, skip to the next subject's path
        subject_id = int(subject_dir)

        # Raise an exception if the path pointed toward is not a directory (a file for example or something else)
        if not os.path.isdir(dn):
            raise Exception
    except:
        continue

    try:
        # Read tables of this subject (ICU stays and events)
        stays = read_stays(os.path.join(args.subjects_root_path, subject_dir))   
        events = read_events(os.path.join(args.subjects_root_path, subject_dir))

        # Assign dataset subset
        subset = 'train'
        subset_validity = df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].any() == \
            df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].all()  # Does the subject has consistent train/test assignment?
        if subset_validity:
            if df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].any():
                subset = 'test'
        else:
           raise Exception 

        # Increment counters (consider last stay if readmitted)
        sub_num[subset]+=1  # Subject numbers

        if len(stays)>1:
            readmit_num[subset]+=1  # Readmissions

        if (stays['gender']=='M').all():
            gender_num[subset]['male']+=1
        elif (stays['gender']=='F').all():
            gender_num[subset]['female']+=1
        else:
            gender_num[subset]['other']+=1  # Genders

        if (stays['age'].iloc[-1]<65):
            age_num[subset]['<65']+=1
        elif (stays['age'].iloc[-1]>=65) and (stays['age'].iloc[-1]<=80):
            age_num[subset]['65-80']+=1
        else:
            age_num[subset]['>80']+=1  # Ages

        measurement_stats[subset]['age']['sum']+=float(stays['age'].iloc[-1])
        measurement_stats[subset]['age']['num_reads']+=1

        if stays['mortality'].iloc[-1]:
            mortality_num[subset]+=1  # Mortalities

        if stays['deterioration'].iloc[-1]:
            deterioration_num[subset]+=1  # Deteriorations

        race_num[stays['race'].iloc[-1]]+=1  # Races

        los_days = int((stays['dischtime'].iloc[-1] - stays['admittime'].iloc[-1]).total_seconds() / (24 * 3600.0))
        bucket_key = f"{los_days}-{los_days+1}"
        if subset not in los_num:
            los_num[subset] = {}
        if bucket_key not in los_num[subset]:
            los_num[subset][bucket_key] = 0
        los_num[subset][bucket_key]+=1  # LOS

        measurement_stats[subset]['los']['sum']+=int((stays['dischtime'].iloc[-1] - stays['admittime'].iloc[-1]).total_seconds() / 3600.0)      # Here los is measured in HOURS!!
        measurement_stats[subset]['los']['num_reads']+=1

    except:
        # Raise  warning error if one of the subject's files can't be read properly
        sys.stderr.write('Error reading from disk for subject: {}\n'.format(subject_id))
        continue

    # Create a data frame containing the stay characteristic data (age, ethniticity, etc.) for all episodes/stays
    episodic_data = assemble_episodic_data(stays, args.category_sys)

    # Clean the events 
    events = map_itemids_to_variables(events, var_map)
    events = clean_events(events)

    # Apply bounds on variables from events
    available_variables = variables[np.isin(variables, events.variable)]                                               # Clinical variables available in the events dataframe
    for clinical_var in available_variables:
        events = remove_outliers_for_variable(events, clinical_var, var_range)

    # If there are no valid events for this subject, skip this instance of the loop to the next subject right away
    if events.shape[0] == 0:
        continue

    # Convert events to time series
    timeseries = convert_events_to_timeseries(events, variables=available_variables)

    # Add pulse pressure to features
    timeseries['Pulse blood pressure'] = timeseries['Systolic blood pressure'] - timeseries['Diastolic blood pressure'] 

    # Fill measurement statistics for the subject
    for vital_sign in available_variables:
        if vital_sign not in measurement_stats[subset]:
            # Add new attricutes of not already there and fill with first subject data
            measurement_stats[subset][vital_sign] = {}
            measurement_stats[subset][vital_sign]['sum'] = float(timeseries[vital_sign].sum())
            measurement_stats[subset][vital_sign]['num_reads'] = int(timeseries[vital_sign].count())
        else:
            # Increment for new subjects having the same attributes
            measurement_stats[subset][vital_sign]['sum']+=float(timeseries[vital_sign].sum())
            measurement_stats[subset][vital_sign]['num_reads']+=int(timeseries[vital_sign].count())

    """
    Extracting separate episodes 
    """

    # Loop over episodes/stays    
    for i in range(stays.shape[0]):
        # Get the stay variables
        stay_id = stays.stay_id.iloc[i]                                                                                # Stay ID
        intime = stays.intime.iloc[i]                                                                                  # Time at admission to icu
        outtime = stays.outtime.iloc[i]                                                                                # Time at discharge from icu
        admittime = stays.admittime.iloc[i]                                                                            # Time at admission to hospital

        # Get the events associated with this stay
        episode = get_events_for_stay(timeseries, stay_id, intime, outtime)
        if episode.shape[0] == 0:
            # Skip this stay if not events are found for it
            continue

        # Add Hours to the features
        episode = add_hours_elapsed_to_events(episode, admittime)

        # Sort episodic time series columns then normalize
        """
            - Empty string "" sorts before all other strings

            - So "Hours" → "" → appears first in sorted list

            - Other columns sort alphabetically: 'BloodPressure', 'HeartRate', 'Temp'
        """
        columns = list(episode.columns)
        columns_sorted = sorted(columns, key=(lambda x: "" if x == "Hours" else x))
        episode = episode[columns_sorted]
        episode = standardizer.discretize(episode, end=None)
        episode['ews'] = calculate_mews_for_dataframe(episode, add_breakdown=False)
        episode = standardizer.normalize(episode)
        
        # Make "Hours" the df index, then add first measured height and weight to episodic data
        episode = episode.set_index('Hours').sort_index(axis=0)
        if stay_id in episodic_data.index:
            # Add weight and height to episodic characteristic data by using the stay ID key
            episodic_data.loc[stay_id, 'Weight'] = get_first_valid_from_timeseries(episode, 'Weight')
            episodic_data.loc[stay_id, 'Height'] = get_first_valid_from_timeseries(episode, 'Height')

        # Save episodic characteristic data to a csv file in the patient's directory
        episodic_data.loc[episodic_data.index == stay_id].to_csv(os.path.join(args.subjects_root_path, subject_dir,
                                                                              'episode{}.csv'.format(i+1)),
                                                                 index_label='Icustay')
        
        # Save episode to csv file in the patient's directory
        episode.to_csv(os.path.join(args.subjects_root_path, subject_dir, 'episode{}_timeseries.csv'.format(i+1)),
                       index_label='Hours')

# Print discretization/normalization statistics
standardizer.print_statistics()

# Save dataset statistic to an external file
with open(args.dataset_stats, 'w') as f:
    mimic4_data = {'sub_num': sub_num, 'readmit_num': readmit_num, 'gender_num': gender_num, 
    'age_num': age_num, 'mortality_num': mortality_num, 'deterioration_num': deterioration_num, 
    'race_num': race_num, 'los_num': los_num, 'measurement_stats': measurement_stats}
    json.dump(mimic4_data, f)
"""
Reviewed on Tue October 21 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

The code breaks up per-subject data into separate episodes (pertaining to ICU stays). 

Time series of events are stored in {SUBJECT_ID}/episode{#}_timeseries.csv (where # counts distinct episodes) 

Episode-level information (patient age, gender, incurance, language, marital status, ethnicity, height, weight) and outcomes (mortality and hospital length of stay) are stored in {SUBJECT_ID}/episode{#}.csv. 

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
from pipeline.preprocessing import assemble_episodic_data, get_race_codes, map_ethnicity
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

with open(args.normalizer_config_file) as f:
    config = json.load(f)

channel_info = {}

var_range = read_variable_ranges(args.reference_range_file)                                                            # Measurement ranges

"""
Creating Episode-Based Files for Patients/Subjects
"""
# Create a normalizer object
standardizer = ClinicalDataStandardizer(config_path=args.normalizer_config_file)
df_test_or_not = pd.read_csv(os.path.join(os.path.dirname(__file__), '../resources/testset_iv_mimic4.csv'), header=None, 
    names=['patient_id', 'value'])
race_codes = get_race_codes(args.category_sys)

# CAP-AI-compatible dataset statistics
mimic4_stats = {
    'categorical static': {
        'race': {
            'count': {
                'train': {key: 0 for key in race_codes},
                'test': {key: 0 for key in race_codes}
            }
        },
        'gender': {
            'count': {
                'train': {'male': 0, 'female': 0, 'other': 0},
                'test': {'male': 0, 'female': 0, 'other': 0}
            }
        }
    },
    'continuous static': {
        'prev_admits': {'count': {'train': 0, 'test': 0}},
        'age': {
            'count': {
                'train': {'<65': 0, '65-80': 0, '>80': 0},
                'test': {'<65': 0, '65-80': 0, '>80': 0}
            },
            'mean': {'train': None, 'test': None},
            'sigma': {'train': None, 'test': None}
        },
        'time_since_arrival_in_hosp_mins': {
            'mean': {'train': None, 'test': None},
            'sigma': {'train': None, 'test': None}
        }
    },
    'outcome': {
        'subjects': {'count': {'train': 0, 'test': 0}},
        'mortality': {'count': {'train': 0, 'test': 0}},
        'mortality_post': {'count': {'train': 0, 'test': 0}},
        'los': {'count': {'train': {}, 'test': {}}}
    }
}

age_values = {'train': [], 'test': []}
wait_values = {'train': [], 'test': []}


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

        # Standardize ethnicity labels before counting and episode generation
        stays['race'] = stays['race'].apply(map_ethnicity)

        # Assign dataset subset
        subset = 'train'
        subset_validity = df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].any() == \
            df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].all()  # Does the subject has consistent train/test assignment?
        if subset_validity:
            if df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].any():
                subset = 'test'
        else:
            raise Exception 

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
    # Calculate pulse pressure only when both BP columns exist
    if {'Systolic blood pressure', 'Diastolic blood pressure'}.issubset(timeseries.columns):
        timeseries['Pulse blood pressure'] = (
            timeseries['Systolic blood pressure']
            - timeseries['Diastolic blood pressure']
        )

    """
    Extracting separate episodes 
    """

    # Loop over episodes/stays   
    retained_stay_indices = []
    retained_wait_times = []
    for i in range(stays.shape[0]):
        # Get the stay variables
        stay_id = stays.stay_id.iloc[i]                                                                                # Stay ID
        intime = stays.intime.iloc[i]                                                                                  # Time at admission to icu
        outtime = stays.outtime.iloc[i]                                                                                # Time at discharge from icu
        admittime = stays.admittime.iloc[i]                                                                            # Time at admission to hospital

        # Get the events associated with this stay
        episode = get_events_for_stay(timeseries, stay_id, intime, outtime)

        # Required vital signs for every ICU stay
        required_variables = [
            'Heart Rate',
            'Temperature',
            'Systolic blood pressure',
            'Diastolic blood pressure',
            'Respiratory rate',
            'Oxygen saturation'
        ]

        # Skip stays without at least one valid measurement of every required vital sign
        if episode.empty or not episode.reindex(columns=required_variables).notna().any().all():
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

        # Collect only channels included in successfully processed episodes
        for med_var in episode.columns:
            if med_var in ('Hours', 'ews', 'Weight', 'Height'):
                continue

            if med_var not in config['is_categorical_channel']:
                raise KeyError(f"Missing channel configuration: {med_var}")

            channel_info[med_var] = {
                'is_categorical': config['is_categorical_channel'][med_var]
            }

            if config['is_categorical_channel'][med_var]:
                values = config['possible_values'][med_var]

                # Only numeric categorical codes are supported by this metadata format
                try:
                    channel_info[med_var]['categ_min'] = int(float(values[0]))
                    channel_info[med_var]['categ_max'] = int(float(values[-1]))
                except (ValueError, TypeError):
                    raise ValueError(
                        f"Categorical channel {med_var!r} has nonnumeric "
                        f"categories: {values!r}. Check its actual encoding."
                    )
            else:
                channel_info[med_var]['mean'] = None
                channel_info[med_var]['sigma'] = None
        
        # Make "Hours" the df index, then add first measured height and weight to episodic data
        episode = episode.set_index('Hours').sort_index(axis=0)
        #if stay_id in episodic_data.index:
        #    # Add weight and height to episodic characteristic data by using the stay ID key
        #    episodic_data.loc[stay_id, 'Weight'] = get_first_valid_from_timeseries(episode, 'Weight')
        #    episodic_data.loc[stay_id, 'Height'] = get_first_valid_from_timeseries(episode, 'Height')
        episode = episode.drop(columns=['Weight', 'Height'], errors='ignore')

        # Save episodic characteristic data to a csv file in the patient's directory
        episodic_data.loc[episodic_data.index == stay_id].to_csv(os.path.join(args.subjects_root_path, subject_dir,
                                                                              'episode{}.csv'.format(i+1)),
                                                                 index_label='Icustay')
        
        # Save episode to csv file in the patient's directory
        episode.to_csv(os.path.join(args.subjects_root_path, subject_dir, 'episode{}_timeseries.csv'.format(i+1)),
                       index_label='Hours')

        retained_stay_indices.append(i)

        valid_hours = pd.to_numeric(episode.index, errors='coerce')
        valid_hours = valid_hours[np.isfinite(valid_hours)]

        if len(valid_hours) > 0:
            retained_wait_times.append(float(valid_hours.min()) * 60.0)


    # Count only subjects with at least one retained ICU episode
    if retained_stay_indices:
        # Use the last retained ICU stay for subject-level attributes,
        # consistent with CAP-AI's last-stay convention.
        last_stay = stays.iloc[retained_stay_indices[-1]]

        mimic4_stats['outcome']['subjects']['count'][subset] += 1

        if len(retained_stay_indices) > 1:
            mimic4_stats['continuous static']['prev_admits']['count'][subset] += 1

        gender = last_stay['gender']
        gender_key = 'male' if gender == 'M' else 'female' if gender == 'F' else 'other'
        mimic4_stats['categorical static']['gender']['count'][subset][gender_key] += 1

        age = float(last_stay['age'])
        if np.isfinite(age):
            age_key = '<65' if age < 65 else '65-80' if age <= 80 else '>80'
            mimic4_stats['continuous static']['age']['count'][subset][age_key] += 1
            age_values[subset].append(age)

        if retained_wait_times:
            wait_values[subset].append(retained_wait_times[-1])

        if bool(last_stay['mortality']):
            mimic4_stats['outcome']['mortality']['count'][subset] += 1

        if 'mortality_post' in stays.columns and bool(last_stay['mortality_post']):
            mimic4_stats['outcome']['mortality_post']['count'][subset] += 1

        race = last_stay['race']
        race_counts = mimic4_stats['categorical static']['race']['count'][subset]
        if race not in race_counts:
            raise ValueError(f"Unrecognized race category: {race!r}")
        race_counts[race] += 1

        los_days = int(
            (last_stay['dischtime'] - last_stay['admittime']).total_seconds()
            / (24 * 3600.0)
        )
        bucket_key = f"{los_days}-{los_days + 1}"
        los_counts = mimic4_stats['outcome']['los']['count'][subset]
        los_counts[bucket_key] = los_counts.get(bucket_key, 0) + 1


channel_info_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '../../Task Datasets/MIMIC4')
        )

os.makedirs(channel_info_dir, exist_ok=True)

channel_info_path = os.path.join(channel_info_dir, 'channel_info.json')

with open(channel_info_path, 'w') as f:
    json.dump(channel_info, f, indent=4)

print(f"Saved channel metadata to: {channel_info_path}")

# Print discretization/normalization statistics
standardizer.print_statistics()


# Calculate age and hospital-arrival-time statistics
for subset in ('train', 'test'):
    for variable, values in (
        ('age', age_values[subset]),
        ('time_since_arrival_in_hosp_mins', wait_values[subset])
    ):
        if values:
            mimic4_stats['continuous static'][variable]['mean'][subset] = float(
                np.mean(values)
            )
            mimic4_stats['continuous static'][variable]['sigma'][subset] = float(
                np.std(values, ddof=1) if len(values) > 1 else 0.0
            )

# Save using CAP-AI's stats.json structure
stats_path = os.path.join(channel_info_dir, 'stats.json')

with open(stats_path, 'w') as f:
    json.dump(mimic4_stats, f, indent=4)

print(f"Saved dataset statistics to: {stats_path}")

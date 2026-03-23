"""
Developed on Mon December 1 2025

Description:

The code breaks up per-subject data into separate episodes (pertaining to hospital admissions). 

Time series of events are stored in {SUBJECT_ID}/episode{#}_timeseries.csv (where # counts distinct episodes) 

Episode-level information (patient age, gender, ethnicity) and outcomes (mortality, deterioration, and hospital length of stay) are stored in {SUBJECT_ID}/episode{#}.csv. 

@developer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import argparse
import os
import sys
from tqdm import tqdm
from pipeline.subject import read_stays, read_events, get_events_for_stay,\
    add_hours_elapsed_to_events
from pipeline.subject import get_first_valid_from_timeseries
from pipeline.preprocessing import assemble_episodic_data, get_race_codes
from pipeline.util import ClinicalDataStandardizer, compute_consciousness_from_news2
import numpy as np
import pandas as pd
import json
import math

"""
Define Shell Script Arguments
"""

# Create the main command-line argument parser with description
parser = argparse.ArgumentParser(description='Extract episodes from per-subject data.')

# Supply the path to the directory that contains subject-based data
parser.add_argument('subjects_root_path', type=str, help='Directory containing subject sub-directories.')

# Supply the path to the file which determines the normalization/discretization parameters
parser.add_argument('--normalizer_config_file', type=str,
                    default=os.path.join(os.path.dirname(__file__), '../resources/normalizer_config.json'),
                    help='Json containing discretization and normalization parameters.')

# Determine the demographics categorization system
parser.add_argument('--category_sys', type=str, default='UK>Global_numeric', help='System used to categorize demographics: \'UK>Local_numeric\' or \'UK>Global_numeric\'')

# Parse arguments, ignoring any unrecognized options (useful for integration)
args, _ = parser.parse_known_args()

"""
Creating Episode-Based Files for Patients/Subjects
"""
# Create a normalizer object, race coding and train-test splits
standardizer = ClinicalDataStandardizer(config_path=args.normalizer_config_file)
df_test_or_not = pd.read_csv(os.path.join(os.path.dirname(__file__), '../resources/testset_iv_capai.csv'), header=None, 
    names=['patient_id', 'value'])
race_codes = get_race_codes(args.category_sys)

# Create dataset statistics dictionary
capai_stats = {
    'categorical static': {
        'race': {'count': {'train': {key: 0 for key in race_codes}, 'test': {key: 0 for key in race_codes}}},
        'gender': {'count': {'train': {'male': 0, 'female': 0, 'other': 0}, 'test': {'male': 0, 'female': 0, 'other': 0}}}
    },
    'continuous static': {
        'prev_admits': {'count': {'train': 0, 'test': 0}},
        'age': {
            'count': {'train': {'<65': 0, '65-80': 0, '>80': 0},
                'test': {'<65': 0, '65-80': 0, '>80': 0}},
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
        'deterioration': {'count': {'train': 0, 'test': 0}},
        'arrest': {'count': {'train': 0, 'test': 0}},
        'los': {'count': {'train': {}, 'test': {}}}
    }
}

# Loop over subject directories
age_sum = {'train': 0, 'test': 0}; age_sq_sum = {'train': 0, 'test': 0}
wait_sum = {'train': 0, 'test': 0}; wait_sq_sum = {'train': 0, 'test': 0}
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
            df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].all()  # Does the subject have consistent train/test assignment?
        if subset_validity:
            if df_test_or_not.loc[df_test_or_not['patient_id'] == subject_id, 'value'].any():
                subset = 'test'
        else:
           raise Exception 

        # Increment counters (consider last stay if readmitted)
        capai_stats['outcome']['subjects']['count'][subset]+=1  # Subject numbers

        if len(stays)>1:
            capai_stats['continuous static']['prev_admits']['count'][subset]+=1  # Readmissions

        if (stays['gender']=='M').all():
            capai_stats['categorical static']['gender']['count'][subset]['male']+=1
        elif (stays['gender']=='F').all():
            capai_stats['categorical static']['gender']['count'][subset]['female']+=1
        else:
            capai_stats['categorical static']['gender']['count'][subset]['other']+=1  # Genders

        if (stays['age'].iloc[-1]<65):
            capai_stats['continuous static']['age']['count'][subset]['<65']+=1
        elif (stays['age'].iloc[-1]>=65) and (stays['age'].iloc[-1]<=80):
            capai_stats['continuous static']['age']['count'][subset]['65-80']+=1
        else:
            capai_stats['continuous static']['age']['count'][subset]['>80']+=1  # Ages

        age_sum[subset]+=float(stays['age'].iloc[-1])
        age_sq_sum[subset]+= float(stays['age'].iloc[-1]) ** 2

        if len(stays['time_since_arrival_in_hosp_mins'].dropna()) > 0:
            wait_sum[subset]+=float(stays['time_since_arrival_in_hosp_mins'].dropna().iloc[-1])
            wait_sq_sum[subset]+= float(stays['time_since_arrival_in_hosp_mins'].dropna().iloc[-1]) ** 2

        if stays['mortality'].iloc[-1]:
            capai_stats['outcome']['mortality']['count'][subset]+=1  # Mortalities (in-hospital only)
        
        if stays['mortality_post'].iloc[-1]:
            capai_stats['outcome']['mortality_post']['count'][subset]+=1  # Mortalities (30 days post-discharge)

        if stays['deterioration'].iloc[-1]:
            capai_stats['outcome']['deterioration']['count'][subset]+=1  # Deteriorations

        if stays['arrest'].iloc[-1]:
            capai_stats['outcome']['arrest']['count'][subset]+=1  # Deteriorations due to cardiac arrest

        capai_stats['categorical static']['race']['count'][subset][stays['race'].iloc[-1]]+=1  # Races

        los_days = int((stays['dischtime'].iloc[-1] - stays['admittime'].iloc[-1]).total_seconds() / (24 * 3600.0))
        bucket_key = f"{los_days}-{los_days+1}"
        if bucket_key not in capai_stats['outcome']['los']['count'][subset]:
            capai_stats['outcome']['los']['count'][subset][bucket_key] = 0
        capai_stats['outcome']['los']['count'][subset][bucket_key]+=1  # LOS
        
    except:
        # Raise  warning error if one of the subject's files can't be read properly
        sys.stderr.write('Error reading from disk for subject: {}\n'.format(subject_id))
        continue

    # Create a data frame containing the stay characteristic data (age, ethniticity, etc.) for all episodes/stays
    episodic_data = assemble_episodic_data(stays, args.category_sys)

    # If there are no valid events for this subject, skip this instance of the loop to the next subject right away
    if events.shape[0] == 0:
        continue

    """
    Extracting separate episodes 
    """

    # Loop over episodes/stays    
    for i in range(stays.shape[0]):
        # Get the stay variables
        stay_id = stays.hadm_id.iloc[i]                                                                                # Stay ID
        intime = stays.admittime.iloc[i]                                                                               # Time at admission to hospital
        outtime = stays.dischtime.iloc[i]                                                                              # Time at discharge from hospital

        # Get the events associated with this stay
        episode = get_events_for_stay(events, stay_id, intime, outtime)
        if episode.shape[0] == 0:
            # Skip this stay if not events are found for it
            continue

        # Add Hours to the features
        episode = add_hours_elapsed_to_events(episode, intime)

        # Sort episodic time series columns then normalize
        """
            - Empty string "" sorts before all other strings

            - So "Hours" → "" → appears first in sorted list

            - Other columns sort alphabetically: 'BloodPressure', 'HeartRate', 'Temp'
        """
        columns = list(episode.drop('subject_id', axis=1).columns)
        columns_sorted = sorted(columns, key=(lambda x: "" if x == "Hours" else x))
        episode = episode[columns_sorted]
        episode = standardizer.discretize(episode, end=None)

        # Make "Hours" the df index, then add first measured height and weight to episodic data
        episode = episode.set_index('Hours').sort_index(axis=0)

        # Save episodic characteristic data to a csv file in the patient's directory
        episodic_data.loc[episodic_data.index == stay_id].to_csv(os.path.join(args.subjects_root_path, subject_dir,
                                                                              'episode{}.csv'.format(i+1)),
                                                                 index_label='Hospstay')

        # Add the oxygen availability label
        is_empty = episode['Oxygen saturation'].isna().any()
        #episode['Oxygen availability'] = int(~is_empty)
        if is_empty:
            print(f'Episode {stay_id} does not have any Oxygen data')
            #episode['Oxygen saturation'] = 0.0

        # Add the consciousness feature
        episode['Consciousness'] = compute_consciousness_from_news2(episode)
        episode['Consciousness'] = episode['Consciousness'].bfill().ffill()

        # Save episode to csv file in the patient's directory
        episode.to_csv(os.path.join(args.subjects_root_path, subject_dir, 'episode{}_timeseries.csv'.format(i+1)),
                       index_label='Hours')

# Print discretization/normalization statistics
standardizer.print_statistics()

# Age sample normal distribution
for subset in ['train', 'test']: 
    num = capai_stats['outcome']['subjects']['count'][subset]

    if num > 0:
        capai_stats['continuous static']['age']['mean'][subset] = age_sum[subset] / num
        capai_stats['continuous static']['time_since_arrival_in_hosp_mins']['mean'][subset] = wait_sum[subset] / num

    if num > 1:
        capai_stats['continuous static']['age']['sigma'][subset] = math.sqrt((age_sq_sum[subset] - (age_sum[subset] ** 2 / num)) / (num - 1))
        capai_stats['continuous static']['time_since_arrival_in_hosp_mins']['sigma'][subset] = math.sqrt((wait_sq_sum[subset] - (wait_sum[subset] ** 2 / num)) / (num - 1))
    else:
        capai_stats['continuous static']['age']['sigma'][subset] = 0.0
        capai_stats['continuous static']['time_since_arrival_in_hosp_mins']['sigma'][subset] = 0.0

# Save dataset statistic to an external file in the Task folder
stats_dir = os.path.join(os.path.dirname(__file__), '../../Task Datasets/CAPAI')
if not os.path.exists(stats_dir):
    # Create the task directory if it doesn't exist yet
    os.makedirs(stats_dir)
with open(os.path.join(stats_dir,'stats.json'), 'w') as f:
    json.dump(capai_stats, f, indent=4)
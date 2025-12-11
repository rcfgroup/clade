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
from pipeline.preprocessing import assemble_episodic_data
from pipeline.util import ClinicalDataStandardizer
import numpy as np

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
# Create a normalizer object
standardizer = ClinicalDataStandardizer(config_path=args.normalizer_config_file)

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
        episode = standardizer.transform(episode, end=None)

        # Make "Hours" the df index, then add first measured height and weight to episodic data
        episode = episode.set_index('Hours').sort_index(axis=0)
        if stay_id in episodic_data.index:
            # Add weight and height to episodic characteristic data by using the stay ID key
            episodic_data.loc[stay_id, 'Weight'] = get_first_valid_from_timeseries(episode, 'Weight')
            episodic_data.loc[stay_id, 'Height'] = get_first_valid_from_timeseries(episode, 'Height')

        # Save episodic characteristic data to a csv file in the patient's directory
        episodic_data.loc[episodic_data.index == stay_id].to_csv(os.path.join(args.subjects_root_path, subject_dir,
                                                                              'episode{}.csv'.format(i+1)),
                                                                 index_label='Hospstay')

        # Save episode to csv file in the patient's directory
        episode.to_csv(os.path.join(args.subjects_root_path, subject_dir, 'episode{}_timeseries.csv'.format(i+1)),
                       index_label='Hours')

# Print discretization/normalization statistics
standardizer.print_statistics()
"""
Reviewed on Mon October 20 2025

Description:

This code is used to validate the subject data extracted from the raw MIMIC-IV csv files by extract_subjects_iv.py.

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os
import argparse
import pandas as pd
from tqdm import tqdm


def is_subject_folder(x):
    """
    Determines if a string represents a valid subject folder name.
    
    In MIMIC dataset organization, each patient (subject) has their own directory
    named with their subject_id. This function validates that a directory name
    follows the expected numeric format for subject folders.
    
    Args:
        x (str): Directory name to check
        
    Returns:
        bool: True if the string contains only digits (valid subject ID), False otherwise
        
    Example:
        >>> is_subject_folder("10001")
        True
        >>> is_subject_folder("reports")
        False
        >>> is_subject_folder("patient_123")
        False

    Reviewer:
        Samer A. Mohamed
    """

    return str.isdigit(x)


def main():

    n_events = 0                                                                                                           # total number of events
    empty_hadm = 0                                                                                                         # hadm_id is empty in events.csv. We exclude such events.
    no_hadm_in_stay = 0                                                                                                    # hadm_id does not appear in stays.csv. We exclude such events.
    no_icustay = 0                                                                                                         # stay_id is empty in events.csv. We try to fix such events.
    recovered = 0                                                                                                          # empty stay_ids are recovered according to stays.csv files (given hadm_id)
    could_not_recover = 0                                                                                                  # empty stay_ids that are not recovered. This should be zero.
    icustay_missing_in_stays = 0                                                                                           # stay_id does not appear in stays.csv. We exclude such events.

    parser = argparse.ArgumentParser()
    parser.add_argument('subjects_root_path', type=str,
                        help='Directory containing subject subdirectories.')
    args = parser.parse_args()
    print(args)

    subdirectories = os.listdir(args.subjects_root_path)
    subjects = list(filter(is_subject_folder, subdirectories))

    # Loop over subject folders
    for subject in tqdm(subjects, desc='Iterating over subjects'):
        # Read the stays csv file and store it in a dataframe
        stays_df = pd.read_csv(os.path.join(args.subjects_root_path, subject, 'stays.csv'))

        # Assert that there is no row with empty stay_id or hadm_id
        assert(not stays_df['stay_id'].isnull().any())
        assert(not stays_df['hadm_id'].isnull().any())

        # Assert there are no repetitions of stay_id or hadm_id -- since admissions with multiple ICU stays were excluded
        assert(len(stays_df['stay_id'].unique()) == len(stays_df['stay_id']))
        assert(len(stays_df['hadm_id'].unique()) == len(stays_df['hadm_id']))

        # Read the events csv file and store it in a dataframe
        events_df = pd.read_csv(os.path.join(args.subjects_root_path, subject, 'events.csv'))
        n_events += events_df.shape[0]                                                                                     # Increment the number of events

        # We drop all events for which hadm_id is empty
        empty_hadm += events_df['hadm_id'].isnull().sum()                                                                  # Increment the number of empty hospital admissions
        events_df = events_df.dropna(subset=['hadm_id'])                                                                   # Drop rows with empty admission IDs

        # Merge events and stays dataframes
        """
        ,merge() method:

            left_on=['hadm_id'], right_on=['hadm_id']: Matches rows using the hadm_id column from both DataFrames

            how='left': Keeps ALL events from events_df, even if no matching ICU stay exists

            suffixes=['', '_r']: Adds _r suffix to duplicate column names from the right DataFrame (stays_df)

            indicator=True: Adds a _merge column showing which DataFrame each row came from
        """
        merged_df = events_df.merge(stays_df, left_on=['hadm_id'], right_on=['hadm_id'],
                                    how='left', suffixes=['', '_r'], indicator=True)

        # We drop all events for which hadm_id is not listed in stays.csv -- since there is no way to know the targets of that stay (for example mortality)
        no_hadm_in_stay += (merged_df['_merge'] == 'left_only').sum()
        merged_df = merged_df[merged_df['_merge'] == 'both']                                                               # Keep only merges that have been successful in both files using h_adm ID

        # if stay_id is empty in stays.csv, we try to recover it
        # we exclude all events for which we could not recover stay_id
        cur_no_icustay = merged_df['stay_id'].isnull().sum()
        no_icustay += cur_no_icustay                                                                                       # Increment number of missing ICU stays
        merged_df.loc[:, 'stay_id'] = merged_df['stay_id'].fillna(merged_df['stay_id_r'])                                  # This line fills missing stay_id values (from events.csv) by using values from the stay_id_r column (from stays.csv)
        recovered += cur_no_icustay - merged_df['stay_id'].isnull().sum()                                                  # Compute and increment the number of recovered stays IDs, thanks to the last step
        could_not_recover += merged_df['stay_id'].isnull().sum()                                                           # Increment the number of unrecoverable stay IDs
        merged_df = merged_df.dropna(subset=['stay_id'])                                                                   # Drop raws with missing stay IDs from the current data frame

        # Now we take a look at the case when stay_id is present in events.csv, but not in stays.csv
        # This mean that stay_id in events.csv is not the same as that of stays.csv for the same hadm_id
        # We drop all such events
        icustay_missing_in_stays += (merged_df['stay_id'] != merged_df['stay_id_r']).sum()                                 # Increment the number of missing ICU stays from the original stays.csv file
        merged_df = merged_df[(merged_df['stay_id'] == merged_df['stay_id_r'])]                                            # Keep only the rows in which stay IDs match from stays.csv and events.csv 

        # Rewrite the events file after validation and processing
        to_write = merged_df[['subject_id', 'hadm_id', 'stay_id', 'charttime', 'itemid', 'value', 'valuenum']]
        to_write.to_csv(os.path.join(args.subjects_root_path, subject, 'events.csv'), index=False)

    # Validation statistics and reporting
    print('\n' + '='*60)
    print('EVENT VALIDATION SUMMARY')
    print('='*60)
    
    print(f'\nTOTAL EVENTS PROCESSED:')
    print(f'  {n_events:,} clinical events across all subjects')
    
    print(f'\nEVENTS EXCLUDED - DATA QUALITY ISSUES:')
    print(f'  {empty_hadm:,} events with missing hospital admission ID (hadm_id)')
    print(f'  {no_hadm_in_stay:,} incidents where hadm_id not found in stays data')
    print(f'  {icustay_missing_in_stays:,} events with inconsistent ICU stay IDs')
    
    print(f'\nICU STAY ID RECOVERY:')
    print(f'  {no_icustay:,} events initially missing ICU stay ID')
    print(f'  {recovered:,} stay IDs successfully recovered from stays data')
    print(f'  {could_not_recover:,} stay IDs could not be recovered')
    
    print(f'\nFINAL DATA QUALITY:')
    valid_events = n_events - empty_hadm - no_hadm_in_stay - could_not_recover - icustay_missing_in_stays
    exclusion_rate = (empty_hadm + no_hadm_in_stay + could_not_recover + icustay_missing_in_stays) / n_events * 100
    print(f'  {valid_events:,} events passed validation ({valid_events/n_events*100:.1f}%)')
    print(f'  {exclusion_rate:.1f}% of events excluded due to data quality issues')
    
    # Data quality assertions
    assert could_not_recover == 0, f"Critical error: {could_not_recover} events could not be linked to ICU stays"
    print(f'\n✓ VALIDATION COMPLETED SUCCESSFULLY')
    print('='*60)


if __name__ == "__main__":
    main()
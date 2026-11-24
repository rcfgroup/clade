"""
Reviewed on Sun October 19 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

This code defines a number of methods used for preprocessing patient data, divided into non-time and time-series processing.

The code is used as a utility for useful data/feature processing for machine learning.

Examples: gender encoding, conversion of diagnosis labels from one standard to another, outlier removal from time-series data, blood pressure reading separation, etc.

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import numpy as np
import re
import pandas as pd
import os
from pandas import DataFrame, Series
from pipeline.util import dataframe_from_csv

###############################
# Non-time series preprocessing
###############################

# Global mappings
g_map = {'F': 1, 'M': 2, 'OTHER': 3, '': 0}                                                             # Gender map

e_map = {
        'US>Local_numeric':                                                                             # US system to local US numerical labeling
        {
            'ASIAN': 1,
            'BLACK': 2,
            'CARIBBEAN ISLAND': 2,
            'HISPANIC': 3,
            'SOUTH AMERICAN': 3,
            'WHITE': 4,
            'MIDDLE EASTERN': 4,
            'PORTUGUESE': 4,
            'AMERICAN INDIAN': 5,
            'NATIVE HAWAIIAN': 5,
            'OTHER': 5,
            'UNABLE TO OBTAIN': 0,
            'PATIENT DECLINED TO ANSWER': 0,
            'UNKNOWN': 0,
            '': 0
        },
        'US>Global_numeric':                                                                            # US system to global numerical labeling
        {
            'ASIAN': 2,
            'BLACK': 3,
            'CARIBBEAN ISLAND': 3,
            'HISPANIC': 4,
            'SOUTH AMERICAN': 4,
            'WHITE': 1,
            'MIDDLE EASTERN': 1,
            'PORTUGUESE': 1,
            'AMERICAN INDIAN': 5,
            'NATIVE HAWAIIAN': 5,
            'OTHER': 5,
            'MULTIPLE RACE': 6,
            'UNABLE TO OBTAIN': 0,
            'PATIENT DECLINED TO ANSWER': 0,
            'UNKNOWN': 0,
            '': 0
        },
        'UK>Local_numeric':                                                                             # UK system to local UK numerical labeling
        {
            # W: White
            'A': 1,      # White - British
            'B': 2,      # White - Irish
            'C': 3,      # White - Any other White background
            
            # M: Mixed/Multiple ethnic groups
            'D': 4,      # Mixed - White and Black Caribbean
            'E': 5,      # Mixed - White and Black African
            'F': 6,      # Mixed - White and Asian
            'G': 7,      # Mixed - Any other mixed background

            # A: Asian or Asian British  
            'H': 8,      # Asian or Asian British - Indian
            'J': 9,      # Asian or Asian British - Pakistani
            'K': 10,     # Asian or Asian British - Bangladeshi
            'L': 11,     # Asian or Asian British - Any other Asian background
            
            # B: Black or Black British
            'M': 12,     # Black or Black British - Caribbean
            'N': 13,     # Black or Black British - African
            'P': 14,     # Black or Black British - Any other Black background
            
            # C: Far East or Chinese
            'R': 15,     # Other Ethnic Groups - Chinese

            # O: Other ethnic groups
            'S': 16,     # Other Ethnic Groups - Any other ethnic group
            
            # Unknown/Not stated
            'Z': 0       # Not stated (patient declined)
        },
        'UK>Global_numeric':                                                                            # UK system to global numerical labeling
        {
            # W: White
            'A': 1,      # White - British
            'B': 1,      # White - Irish
            'C': 1,      # White - Any other White background
            
            # M: Mixed/Multiple ethnic groups
            'D': 6,      # Mixed - White and Black Caribbean
            'E': 6,      # Mixed - White and Black African
            'F': 6,      # Mixed - White and Asian
            'G': 6,      # Mixed - Any other mixed background

            # A: Asian or Asian British  
            'H': 2,      # Asian or Asian British - Indian
            'J': 2,      # Asian or Asian British - Pakistani
            'K': 2,      # Asian or Asian British - Bangladeshi
            'L': 2,      # Asian or Asian British - Any other Asian background
            
            # B: Black or Black British
            'M': 3,      # Black or Black British - Caribbean
            'N': 3,      # Black or Black British - African
            'P': 3,      # Black or Black British - Any other Black background
            
            # C: Far East or Chinese
            'R': 2,      # Other Ethnic Groups - Chinese

            # O: Other ethnic groups
            'S': 5,      # Other Ethnic Groups - Any other ethnic group

            # U: Other US-based races
            'US': 4,     # Hispanics/Latinos
            
            # Unknown/Not stated
            'Z': 0       # Not stated (patient declined)
        }
        }                                                                                               # Ethnicity map

i_map = {'US':
        {
        'MEDICARE': 1,      # Care for elders and people with disabilities
        'MEDICAID': 2,      # Aid healthcare for people with limited income
        'PRIVATE': 3,       # Healthcare secured through employers or the private sector
        'SELF PAY': 4,      # People paying for their own treatment
        'NO CHARGE': 5,     # Free service at no charge
        'OTHER': 0,         # Other unkown payment option
        '': 0               # Other unkown payment option
        }
        }                                                                                               # Insurance map

l_map = {'ENGLISH': 1,
         '?': 0,
         'OTHER': 0,
         '': 0}                                                                                         # Language map

m_map = {'SINGLE': 1,
         'MARRIED': 2,
         'WIDOWED': 3,
         'DIVORCED': 4,
         'OTHER': 0,
         '': 0}                                                                                         # Marital status map

def get_race_codes(demo_sys):
    """
    Gets race codes associated with a specific demographic coding system.
    
    Args:
        demo_sys (str): Demographic coding system.
        
    Returns:
        dict: Dictionary with race keys and mappings 

    Reviewer:
        Samer A. Mohamed
    """

    return e_map[demo_sys]

def transform_gender(gender_series):
    """
    Transforms gender string values to standardized integer labels using a global mapping.
    
    Args:
        gender_series (pandas.Series): Series containing gender values as strings
        
    Returns:
        dict: Dictionary with key 'Gender' containing Series of integer labels
            
    Raises:
        NameError: If global `g_map` is not defined
        ValueError: If `g_map` is invalid or missing 'OTHER' key

    Reviewer:
        Samer A. Mohamed
    """
    
    global g_map
    
    # Validate global mapping
    if 'g_map' not in globals():
        raise NameError("transform_gender(): Global gender mapping 'g_map' is not defined")
    
    if not isinstance(g_map, dict) or 'OTHER' not in g_map:
        raise ValueError("transform_gender(): Global 'g_map' must be a dictionary containing 'OTHER' key")
    
    # Validate input
    if not isinstance(gender_series, pd.Series):
        raise TypeError("transform_gender(): Input must be pandas Series")
    
    # Map values with fallback to OTHER
    return {'Gender': gender_series.fillna('').apply(
        lambda s: g_map[s.upper()] if s.upper() in g_map else g_map['OTHER']
    )}

def map_ethnicity(value):
    """
    Standardize US ethnicity labels using substring matching.
    Unknown or missing values are mapped to 'UNKNOWN'.
    """
    if pd.isna(value):
        return 'UNKNOWN'

    value = str(value).strip().upper()

    # Check exact matches first
    mapping = e_map['US>Global_numeric']

    if value in mapping:
        return value

    # Match recognized categories within longer strings
    for category in mapping:
        if category and category in value:
            return category

    return 'UNKNOWN'

def transform_ethnicity(ethnicity_series, classif_sys):
    """
    Transforms ethnicity string values to standardized integer labels using a global mapping.
    
    Args:
        ethnicity_series (pandas.Series): Series containing ethnicity values as strings
        classif_sys (str): Ethnicity classification system
        
    Returns:
        dict: Dictionary with key 'Ethnicity' containing Series of integer labels
            
    Raises:
        NameError: If global `e_map` is not defined
        ValueError: If `e_map` is invalid or missing 'OTHER' key
        ValueError: If demographic categorization key is incorrect

    Reviewer:
        Samer A. Mohamed
    """
    
    global e_map
    
    # Validate global mapping
    if 'e_map' not in globals():
        raise NameError("transform_ethnicity(): Global ethnicity mapping 'e_map' is not defined")
    
    if not isinstance(e_map, dict):
        raise ValueError("transform_ethnicity(): Global 'e_map' must be a dictionary")

    if classif_sys not in e_map:
        raise ValueError(f"transform_ethnicity(): Chosen demographic system doesn't contain {classif_sys} key, , choose from {e_map.keys()}")
    
    # Validate input
    if not isinstance(ethnicity_series, pd.Series):
        raise TypeError("transform_ethnicity(): Input must be pandas Series")
    
    # Aggregate ethnicity categories
    def aggregate_ethnicity(ethnicity_str):
        return ethnicity_str.replace(' OR ', '/').split(' - ')[0].split('/')[0].upper()
    
    ethnicity_series = ethnicity_series.apply(aggregate_ethnicity)
    
    # Map values with fallback to OTHER
    return {'Ethnicity': ethnicity_series.fillna('').apply(
        lambda s: e_map[classif_sys][s] if s in e_map[classif_sys] else 0
    )}


def transform_insurance(insurance_series, classif_country):
    """
    Transforms insurance string values to standardized integer labels using a global mapping.
    
    Args:
        insurance_series (pandas.Series): Series containing insurance values as strings
        classif_country (str): Classification country
        
    Returns:
        dict: Dictionary with key 'Insurance' containing Series of integer labels
            
    Raises:
        NameError: If global `i_map` is not defined
        ValueError: If `i_map` is invalid or missing 'OTHER' key
        ValueError: If demographic categorization key is incorrect

    Developer:
        Samer A. Mohamed
    """
    
    global i_map
    
    # Validate global mapping
    if 'i_map' not in globals():
        raise NameError("transform_insurance(): Global insurance mapping 'i_map' is not defined")
    
    if not isinstance(i_map, dict):
        raise ValueError("transform_insurance(): Global 'i_map' must be a dictionary containing 'OTHER' key")

    if classif_country not in i_map:
        raise ValueError(f"transform_insurance(): Demographic key {classif_country} is incorrect, choose from {i_map.keys()}")
    
    # Validate input
    if not isinstance(insurance_series, pd.Series):
        raise TypeError("transform_insurance(): Input must be pandas Series")
    
    # Aggregate insurance categories
    def aggregate_insurance(insurance_str):
        return insurance_str.replace('-', ' ').upper()
    
    insurance_series = insurance_series.fillna('').astype(str).apply(aggregate_insurance)
    
    # Map values with fallback to OTHER
    return {'Insurance': insurance_series.fillna('').apply(
        lambda s: i_map[classif_country][s] if s in i_map[classif_country] else 0
    )}

def transform_language(language_series):
    """
    Transforms language string values to standardized integer labels using a global mapping.
    
    Args:
        language_series (pandas.Series): Series containing language values as strings
        
    Returns:
        dict: Dictionary with key 'Language' containing Series of integer labels
            
    Raises:
        NameError: If global `l_map` is not defined
        ValueError: If `l_map` is invalid or missing 'OTHER' key

    Developer:
        Samer A. Mohamed
    """
    
    global l_map
    
    # Validate global mapping
    if 'l_map' not in globals():
        raise NameError("transform_language(): Global language mapping 'l_map' is not defined")
    
    if not isinstance(l_map, dict) or 'OTHER' not in l_map:
        raise ValueError("transform_language(): Global 'l_map' must be a dictionary containing 'OTHER' key")
    
    # Validate input
    if not isinstance(language_series, pd.Series):
        raise TypeError("transform_language(): Input must be pandas Series")
    
    # Aggregate language categories
    def aggregate_language(language_str):
        return language_str.replace('?', '').upper()
    
    # Standardize language labels
    language_series = (
        language_series
        .fillna('')
        .astype(str)
        .str.strip()
        .str.upper()
        .str.replace('?', '', regex=False)
    )

    # Encode language categories
    return {
        'Language': language_series.map(l_map).fillna(l_map['OTHER']).astype(int)
    }


def transform_status(status_series):
    """
    Transforms marital status string values to standardized integer labels using a global mapping.
    
    Args:
        status_series (pandas.Series): Series containing marital status values as strings
        
    Returns:
        dict: Dictionary with key 'Status' containing Series of integer labels
            
    Raises:
        NameError: If global `m_map` is not defined
        ValueError: If `m_map` is invalid or missing 'OTHER' key

    Developer:
        Samer A. Mohamed
    """
    
    global m_map
    
    # Validate global mapping
    if 'm_map' not in globals():
        raise NameError("transform_status(): Global language mapping 'm_map' is not defined")
    
    if not isinstance(m_map, dict) or 'OTHER' not in m_map:
        raise ValueError("transform_status(): Global 'm_map' must be a dictionary containing 'OTHER' key")
    
    # Validate input
    if not isinstance(status_series, pd.Series):
        raise TypeError("transform_status(): Input must be pandas Series")
    
    # Map values with fallback to OTHER
    return {'Status': status_series.fillna('').apply(
        lambda s: m_map[s.upper()] if s.upper() in m_map else m_map['OTHER']
    )}


def assemble_episodic_data(stays, classif_sys):
    """
    Assembles episodic data for stays by combining demographic features and computing hospital 
        length of stay.
    
    Args:
        stays (pandas.DataFrame): Stays data with columns:
            hadm_id, age, mortality, deterioration, gender, ethnicity/race, etc.
        classif_sys (str): Demographic classification system
            
    Returns:
        pandas.DataFrame: Combined feature matrix with:
            - Index: stay_id or hosp_id (depending on which stay the vital signs are derived from)
            - Columns: Ethnicity, Gender, Age, Height, Weight, Length of Stay, Mortality, etc.
    
    Raises:
        KeyError: If required columns are missing from input DataFrames
        ValueError: If input data validation fails

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input DataFrames
    if not isinstance(stays, pd.DataFrame):
        raise TypeError("assemble_episodic_data(): Stays must be pandas DataFrames")
    
    # Check for required columns in stays
    required_stays_columns = ['hadm_id', 'subject_id', 'age', 'mortality', 'gender', 'race', 'prev_admit']
    missing_stays = [col for col in required_stays_columns if col not in stays.columns]
    if missing_stays:
        raise KeyError(f"assemble_episodic_data(): Missing required columns in stays: {missing_stays}")
    
    # Assemble basic episodic data
    length_of_hospital_stay = (stays.dischtime - stays.admittime).dt.total_seconds() / (24 * 3600.0)
    data = {
        'Hospstay': stays.hadm_id,
        'Subject': stays.subject_id,
        'Previous': stays.prev_admit,
        'Age': stays.age, 
        'Length of Hosp Stay': length_of_hospital_stay,
        'Mortality': stays.mortality
    }

    if 'stay_id' in stays.columns:
        data['Icustay'] = stays.stay_id
    if 'mortality_post' in stays.columns:
        data['Mortality_post'] = stays.mortality_post
    if 'los' in stays.columns:
        data['Length of ICU Stay'] = stays.los
    if 'time_since_arrival_in_hosp_mins' in stays.columns:
        data['Time_till_measure'] = stays.time_since_arrival_in_hosp_mins
    
    # Add transformed demographic features
    data.update(transform_gender(stays.gender))
    data.update(transform_ethnicity(stays.race, classif_sys))
    if 'insurance' in stays.columns:
        if 'US' in classif_sys:
            data.update(transform_insurance(stays.insurance, 'US'))
    if 'language' in stays.columns:
        data.update(transform_language(stays.language))
    if 'marital_status' in stays.columns:
        data.update(transform_status(stays.marital_status))
    
    # Create DataFrame and set index
    if 'Icustay' in data:
        data = pd.DataFrame(data).set_index('Icustay')
    else:
        data = pd.DataFrame(data).set_index('Hospstay')
    
    # Define your desired column order
    desired_order = ['Hospstay', 'Subject', 'Previous', 'Ethnicity', 'Gender', 'Age', 'Insurance', 
                'Language', 'Status', 'Height', 'Weight', 'Length of Hosp Stay', 
                'Length of ICU Stay', 'Mortality', 'Mortality_post', 'Time_till_measure']

    # Filter to only include columns that exist in the DataFrame
    existing_columns = [col for col in desired_order if col in data.columns]

    # Reorder using only existing columns
    data = data[existing_columns]
    
    # Return
    return data


###################################
# Time series preprocessing
###################################

def read_itemid_to_variable_map(fn, variable_column='LEVEL2'):
    """
    Loads and processes a mapping file linking clinical item IDs to standardized variable names.
    
    Args:
        fn (str): Path to the mapping CSV file
        variable_column (str): Column name containing standardized variable names
        
    Returns:
        pandas.DataFrame: Cleaned mapping with columns:
            - variable: Standardized variable name
            - itemid: Clinical measurement item ID as integer
            - mimic_label: Original MIMIC label description
            
    Raises:
        FileNotFoundError: If mapping file doesn't exist
        KeyError: If required columns are missing
        ValueError: If data validation fails

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate file exists and load data
    if not os.path.exists(fn):
        raise FileNotFoundError(f"read_itemid_to_variable_map(): Mapping file not found: {fn}")
    
    try:
        var_map = pd.read_csv(fn).fillna('').astype(str)
    except Exception as e:
        raise ValueError(f"read_itemid_to_variable_map(): Failed to read mapping file: {e}")
    
    # Validate required columns exist
    required_columns = [variable_column, 'COUNT', 'STATUS', 'ITEMID', 'MIMIC LABEL']
    missing_columns = [col for col in required_columns if col not in var_map.columns]
    if missing_columns:
        raise KeyError(f"read_itemid_to_variable_map(): Missing required columns in mapping file: {missing_columns}")
    
    # Convert COUNT to integer with validation
    try:
        var_map['COUNT'] = var_map['COUNT'].astype(int)
    except ValueError:
        raise ValueError("read_itemid_to_variable_map(): COUNT column contains non-integer values")
    
    # Filter to valid, ready-to-use mappings (pick only tests with valid names, count of measurements in MIMIC > 0 and with reliable measurements that can be considered 'ready' to use)
    var_map = var_map[
        (var_map[variable_column] != '') & 
        (var_map['COUNT'] > 0) & 
        (var_map['STATUS'] == 'ready')
    ]
    
    # Convert ITEMID to integer with validation
    try:
        var_map['ITEMID'] = var_map['ITEMID'].astype(int)
    except ValueError:
        raise ValueError("read_itemid_to_variable_map(): ITEMID column contains non-integer values")
    
    # Select and rename columns
    var_map = var_map[[variable_column, 'ITEMID', 'MIMIC LABEL']]
    var_map = var_map.rename({
        variable_column: 'variable', 
        'MIMIC LABEL': 'mimic_label'
    }, axis=1)
    
    # Standardize column names to lowercase
    var_map.columns = var_map.columns.str.lower()
    
    return var_map


def map_itemids_to_variables(events, var_map):
    """
    Maps clinical event item IDs to standardized variable names.
    
    Args:
        events (pandas.DataFrame): Clinical events data with itemid column
        var_map (pandas.DataFrame): Mapping from itemid to variable names
        
    Returns:
        pandas.DataFrame: Events data with added variable and mimic_label columns
        
    Raises:
        KeyError: If required itemid columns are missing
        ValueError: If merge results in empty DataFrame

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate inputs
    if not isinstance(events, pd.DataFrame) or not isinstance(var_map, pd.DataFrame):
        raise TypeError("map_itemids_to_variables(): Both events and var_map must be pandas DataFrames")
    
    if 'itemid' not in events.columns:
        raise KeyError("map_itemids_to_variables(): events DataFrame must contain 'itemid' column")
    
    if 'itemid' not in var_map.columns:
        raise KeyError("map_itemids_to_variables(): var_map DataFrame must contain 'itemid' column")
    
    # Merge events with variable mapping
    merged_events = events.merge(var_map, on='itemid', how='inner')
    
    # Check if merge was successful
    if merged_events.empty:
        raise ValueError("map_itemids_to_variables(): Merge resulted in empty DataFrame - no matching itemids found")
    
    return merged_events


def read_variable_ranges(fn, variable_column='LEVEL2'):
    """
    Loads and processes clinical variable value ranges for data validation and cleaning.
    
    Args:
        fn (str): Path to the variable ranges CSV file
        variable_column (str): Column name containing variable names
        
    Returns:
        pandas.DataFrame: Cleaned ranges with:
            - Index: variable names
            - Columns: outlier_low, valid_low, impute, valid_high, outlier_high
            
    Raises:
        FileNotFoundError: If ranges file doesn't exist
        KeyError: If required columns are missing
        ValueError: If data validation fails

    Reviewer:
        Samer A. Mohamed
    """
    
    # Define required range columns
    columns = [variable_column, 'OUTLIER LOW', 'VALID LOW', 'VALID HIGH', 'OUTLIER HIGH']
    
    # Validate file exists and load data
    if not os.path.exists(fn):
        raise FileNotFoundError(f"read_variable_ranges(): Variable ranges file not found: {fn}")
    
    try:
        var_ranges = pd.read_csv(fn, index_col=None, usecols=columns)
    except Exception as e:
        raise ValueError(f"read_variable_ranges(): Failed to read variable ranges file: {e}")
    
    # Validate required columns exist
    missing_columns = [col for col in columns if col not in var_ranges.columns]
    if missing_columns:
        raise KeyError(f"read_variable_ranges(): Missing required columns in ranges file: {missing_columns}")
    
    # Select and rename columns
    var_ranges = var_ranges[columns]
    rename_dict = {
        variable_column: 'variable',
        'OUTLIER LOW': 'outlier_low',
        'VALID LOW': 'valid_low', 
        'VALID HIGH': 'valid_high',
        'OUTLIER HIGH': 'outlier_high'
    }
    var_ranges = var_ranges.rename(rename_dict, axis=1)
    
    # Remove duplicate variable definitions
    var_ranges = var_ranges.drop_duplicates(subset='variable', keep='first')
    
    # Set index and return only complete range definitions
    var_ranges.set_index('variable', inplace=True)
    return var_ranges.loc[var_ranges.notnull().all(axis=1)]


def remove_outliers_for_variable(events, variable, ranges):
    """
    Applies clinical value range validation and outlier removal for a specific variable.
    
    Args:
        events (pandas.DataFrame): Clinical events data with 'variable' and 'value' columns
        variable (str): Name of the variable to process
        ranges (pandas.DataFrame): Variable ranges with outlier/valid boundaries
        
    Returns:
        pandas.DataFrame: Events with outliers handled for the specified variable
        
    Raises:
        KeyError: If required columns are missing from events or ranges

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate inputs
    if not isinstance(events, pd.DataFrame) or not isinstance(ranges, pd.DataFrame):
        raise TypeError("remove_outliers_for_variable(): events and ranges must be pandas DataFrames")
    
    required_events_columns = ['variable', 'value']
    missing_events_columns = [col for col in required_events_columns if col not in events.columns]
    if missing_events_columns:
        raise KeyError(f"remove_outliers_for_variable(): Missing required columns in events: {missing_events_columns}")
    
    required_ranges_columns = ['outlier_low', 'valid_low', 'valid_high', 'outlier_high']
    missing_ranges_columns = [col for col in required_ranges_columns if col not in ranges.columns]
    if missing_ranges_columns:
        raise KeyError(f"remove_outliers_for_variable(): Missing required columns in ranges: {missing_ranges_columns}")
    
    # Skip if variable not in ranges
    if variable not in ranges.index:
        return events
    
    # Get events for this variable
    variable_mask = (events.variable == variable)
    variable_events = events.loc[variable_mask, 'value'].copy()

    # Convert to numeric
    if not pd.api.types.is_numeric_dtype(variable_events):
        variable_events = pd.to_numeric(variable_events, errors='coerce')
    
    # Apply outlier handling
    # Values outside outlier range → NaN (extreme outliers)
    outlier_low = ranges.loc[variable, 'outlier_low']
    outlier_high = ranges.loc[variable, 'outlier_high']
    variable_events.loc[variable_events < outlier_low] = np.nan
    variable_events.loc[variable_events > outlier_high] = np.nan
    
    # Values outside valid range → capped at valid boundaries (implausible but kept)
    valid_low = ranges.loc[variable, 'valid_low']
    valid_high = ranges.loc[variable, 'valid_high']
    variable_events.loc[variable_events < valid_low] = valid_low
    variable_events.loc[variable_events > valid_high] = valid_high
    
    # Update events with cleaned values
    events.loc[variable_mask, 'value'] = variable_events
    
    return events


def clean_sbp(df):
    """
    Cleans systolic blood pressure values by extracting systolic component from 'systolic/diastolic' format.
    
    Args:
        df (pandas.DataFrame): Data containing blood pressure values with 'value' column
        
    Returns:
        pandas.Series: Cleaned systolic blood pressure values as floats
        
    Raises:
        KeyError: If 'value' column is missing
        ValueError: If blood pressure format is invalid

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_sbp(): Input must be a pandas DataFrame")
    
    if 'value' not in df.columns:
        raise KeyError("clean_sbp(): DataFrame must contain 'value' column")
    
    # Convert to string for pattern matching
    v = df.value.astype(str).copy()
    
    # Find blood pressure measurements in 'systolic/diastolic' format
    bp_pattern = r'^(\d+)/(\d+)$'
    
    # Extract values in ONE operation (no double matching)
    extracted = v.str.extract(bp_pattern)
    
    # Where pattern matches, use systolic value (group 1)
    bp_mask = ~extracted[0].isna()
    v.loc[bp_mask] = extracted.loc[bp_mask, 0]  # group(1) = systolic, group(2) = diastolic
    
    # Convert to float, handling any conversion errors
    try:
        return v.astype(float)
    except ValueError as e:
        raise ValueError(f"clean_sbp(): Failed to convert SBP values to float: {e}")


def clean_dbp(df):
    """
    Cleans diastolic blood pressure values by extracting diastolic component from 'systolic/diastolic' format.
    
    Args:
        df (pandas.DataFrame): Data containing blood pressure values with 'value' column
        
    Returns:
        pandas.Series: Cleaned diastolic blood pressure values as floats
        
    Raises:
        KeyError: If 'value' column is missing
        ValueError: If blood pressure format is invalid

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_dbp(): Input must be a pandas DataFrame")
    
    if 'value' not in df.columns:
        raise KeyError("clean_dbp(): DataFrame must contain 'value' column")
    
    # Convert to string for pattern matching
    v = df.value.astype(str).copy()
    
    # Find blood pressure measurements in 'systolic/diastolic' format
    bp_pattern = r'^(\d+)/(\d+)$'
    
    # Extract values in ONE operation (no double matching)
    extracted = v.str.extract(bp_pattern)
    
    # Where pattern matches, use diastolic value (group 2)
    bp_mask = ~extracted[0].isna()
    v.loc[bp_mask] = extracted.loc[bp_mask, 1]  # group(1) = systolic, group(2) = diastolic
    
    # Convert to float, handling any conversion errors
    try:
        return v.astype(float)
    except ValueError as e:
        raise ValueError(f"clean_dbp(): Failed to convert DBP values to float: {e}")


def clean_crr(df):
    """
    Converts capillary refill rate qualitative assessments to numerical codes.
    
    Args:
        df (pandas.DataFrame): Data containing CRR values with 'value' column
        
    Returns:
        pandas.Series: Numerical CRR codes:
            - 0: Normal/Brisk (<3 seconds)
            - 1: Abnormal/Delayed (>3 seconds) 
            - NaN: Unmapped or unknown values
            
    Raises:
        KeyError: If 'value' column is missing

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_crr(): Input must be a pandas DataFrame")
    
    if 'value' not in df.columns:
        raise KeyError("clean_crr(): DataFrame must contain 'value' column")
    
    # Initialize result series with NaN
    v = pd.Series(np.full(df.shape[0], np.nan), index=df.index)
    
    # Convert values to string for consistent comparison
    df_value_str = df.value.astype(str)
    
    # Map normal/brisk responses to 0
    normal_mask = (df_value_str == 'Normal <3 secs') | (df_value_str == 'Brisk')
    v.loc[normal_mask] = 0
    
    # Map abnormal/delayed responses to 1
    abnormal_mask = (df_value_str == 'Abnormal >3 secs') | (df_value_str == 'Delayed')
    v.loc[abnormal_mask] = 1
    
    return v


def clean_fio2(df):
    """
    Cleans fractional inspired oxygen (FiO₂) values by converting percentages to fractions.
    
    Handles mixed data where FiO₂ values may be recorded as:
    - Fractions (0.21-1.0) representing 21%-100% oxygen
    - Percentages (21-100) that need conversion to fractions
    - Excludes values with 'torr' units (incorrect measurement)
    
    Args:
        df (pandas.DataFrame): Data containing FiO₂ values with 'value' and 'valuenum' columns
        
    Returns:
        pandas.Series: Cleaned FiO₂ values as fractions (0.01-1.0)
        
    Raises:
        KeyError: If required columns are missing
        ValueError: If value conversion fails

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_fio2(): Input must be a pandas DataFrame")
    
    required_columns = ['value', 'valuenum']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"clean_fio2(): Missing required columns: {missing_columns}")
    
    # Convert values to float
    try:
        v = df.value.astype(float).copy()
    except ValueError as e:
        raise ValueError(f"clean_fio2(): Failed to convert FiO₂ values to float: {e}")
    
    # Identify values that need conversion from percentage to fraction
    # Exclude values with 'torr' in the unit description
    has_torr = df.valuenum.fillna('').astype(str).str.lower().str.contains('torr')
    
    # Identify string values and values > 1.0 that need scaling
    is_string_type = df.value.apply(lambda x: isinstance(x, str))
    needs_scaling = (~has_torr) & (is_string_type | (~is_string_type & (v > 1.0)))
    
    # Convert percentages to fractions
    v.loc[needs_scaling] = v[needs_scaling] / 100.0
    
    return v

def clean_lab(df):
    """
    Cleans laboratory values by removing non-numeric entries (e.g., 'ERROR', text values).
    
    Handles common data quality issues in lab measurements where:
    - Values may be recorded as 'ERROR', 'CANCELLED', or other text
    - Non-numeric entries need to be converted to NaN for analysis
    
    Args:
        df (pandas.DataFrame): Data containing laboratory values with 'value' column
        
    Returns:
        pandas.Series: Cleaned laboratory values as floats with invalid entries as NaN
        
    Raises:
        KeyError: If 'value' column is missing

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_lab(): Input must be a pandas DataFrame")
    
    if 'value' not in df.columns:
        raise KeyError("clean_lab(): DataFrame must contain 'value' column")
    
    v = df.value.copy()
    
    # Identify non-numeric values using regex pattern
    # Pattern matches: integers, decimals, and numbers with decimal points
    numeric_pattern = r'^(\d+(\.\d*)?|\.\d+)$'
    is_numeric = v.apply(lambda s: bool(re.match(numeric_pattern, str(s))) if pd.notna(s) else False)
    
    # Convert non-numeric values to NaN
    v.loc[~is_numeric] = np.nan
    
    # Convert to float
    return v.astype(float)


def clean_o2sat(df):
    """
    Cleans oxygen saturation (O2Sat) values by handling unit inconsistencies and non-numeric entries.
    
    Converts values that are:
    - Non-numeric (e.g., 'ERROR') → NaN
    - Fractions (0.0-1.0) → percentages (0-100) by multiplying by 100
    - Percentages (0-100) → unchanged
    
    Args:
        df (pandas.DataFrame): Data containing O2Sat values with 'value' column
        
    Returns:
        pandas.Series: Cleaned O2Sat values as percentages (0-100)
        
    Raises:
        KeyError: If 'value' column is missing

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_o2sat(): Input must be a pandas DataFrame")
    
    if 'value' not in df.columns:
        raise KeyError("clean_o2sat(): DataFrame must contain 'value' column")
    
    v = df.value.copy()
    
    # Remove non-numeric values (e.g., 'ERROR', text)
    numeric_pattern = r'^(\d+(\.\d*)?|\.\d+)$'
    is_numeric = v.apply(lambda s: bool(re.match(numeric_pattern, str(s))) if pd.notna(s) else False)
    v.loc[~is_numeric] = np.nan
    
    # Convert to float and handle fractional values
    v = v.astype(float)
    
    # Convert fractions (0-1) to percentages (0-100)
    fractional_mask = (v > 0) & (v <= 1)
    fractional_count = fractional_mask.sum()
    if fractional_count > 0:
        v.loc[fractional_mask] = v[fractional_mask] * 100.0
    
    return v


def clean_temperature(df):
    """
    Cleans temperature values by converting Fahrenheit to Celsius and handling ambiguous ranges.
    
    Identifies Fahrenheit temperatures using:
    - Unit descriptions containing 'F' in valuenum or mimic_label
    - Values in ambiguous range (79-105) that are likely Fahrenheit
    Converts identified Fahrenheit values to Celsius.
    
    Args:
        df (pandas.DataFrame): Data containing temperature values with 'value', 'valuenum', 
                              and 'mimic_label' columns
        
    Returns:
        pandas.Series: Cleaned temperature values in Celsius
        
    Raises:
        KeyError: If required columns are missing
        ValueError: If value conversion fails

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_temperature(): Input must be a pandas DataFrame")
    
    required_columns = ['value', 'valuenum', 'mimic_label']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"clean_temperature(): Missing required columns: {missing_columns}")
    
    # Convert values to float
    try:
        v = df.value.astype(float).copy()
    except ValueError as e:
        raise ValueError(f"clean_temperature(): Failed to convert temperature values to float: {e}")
    
    # Identify Fahrenheit temperatures
    # 1. Check unit descriptions
    unit_has_f = (df.valuenum.fillna('').astype(str).str.lower().str.contains('f') | 
                  df.mimic_label.fillna('').astype(str).str.lower().str.contains('f'))
    
    # 2. Check ambiguous range (79-105°F ≈ 26-40°C - overlaps with possible Celsius)
    in_ambiguous_range = (v >= 79) & (v <= 105)
    
    # Combine criteria for Fahrenheit identification
    is_fahrenheit = unit_has_f | in_ambiguous_range
    
    # Convert Fahrenheit to Celsius
    fahrenheit_count = is_fahrenheit.sum()
    if fahrenheit_count > 0:
        v.loc[is_fahrenheit] = (v[is_fahrenheit] - 32) * 5.0 / 9.0
    
    return v


def clean_weight(df):
    """
    Cleans weight values by converting ounces and pounds to kilograms.
    
    Handles mixed units in weight measurements:
    - Ounces (oz) → converted to pounds, then to kilograms
    - Pounds (lb) → converted directly to kilograms
    - Kilograms → unchanged
    
    Args:
        df (pandas.DataFrame): Data containing weight values with 'value', 'valuenum', 
                              and 'mimic_label' columns
        
    Returns:
        pandas.Series: Cleaned weight values in kilograms
        
    Raises:
        KeyError: If required columns are missing
        ValueError: If value conversion fails

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_weight(): Input must be a pandas DataFrame")
    
    required_columns = ['value', 'valuenum', 'mimic_label']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"clean_weight(): Missing required columns: {missing_columns}")
    
    # Convert values to float
    try:
        v = df.value.astype(float).copy()
    except ValueError as e:
        raise ValueError(f"clean_weight(): Failed to convert weight values to float: {e}")
    
    # Convert ounces to pounds (1 lb = 16 oz)
    has_oz = (df.valuenum.fillna('').astype(str).str.lower().str.contains('oz') | 
              df.mimic_label.fillna('').astype(str).str.lower().str.contains('oz'))
    
    oz_count = has_oz.sum()
    if oz_count > 0:
        v.loc[has_oz] = v[has_oz] / 16.0 * 0.453592  # oz → lb → kg
    
    # Convert pounds to kilograms (1 lb = 0.453592 kg)
    has_lb = (df.valuenum.fillna('').astype(str).str.lower().str.contains('lb') | 
              df.mimic_label.fillna('').astype(str).str.lower().str.contains('lb'))
    
    lb_count = has_lb.sum()
    if lb_count > 0:
        v.loc[has_lb] = v[has_lb] * 0.453592
    
    return v


def clean_height(df):
    """
    Cleans height values by converting inches to centimeters.
    
    Handles mixed units in height measurements:
    - Inches (in) → converted to centimeters
    - Centimeters → unchanged
    
    Args:
        df (pandas.DataFrame): Data containing height values with 'value', 'valuenum', 
                              and 'mimic_label' columns
        
    Returns:
        pandas.Series: Cleaned height values in centimeters
        
    Raises:
        KeyError: If required columns are missing
        ValueError: If value conversion fails

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_height(): Input must be a pandas DataFrame")
    
    required_columns = ['value', 'valuenum', 'mimic_label']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(f"clean_height(): Missing required columns: {missing_columns}")
    
    # Convert values to float
    try:
        v = df.value.astype(float).copy()
    except ValueError as e:
        raise ValueError(f"clean_height(): Failed to convert height values to float: {e}")
    
    # Convert inches to centimeters (1 inch = 2.54 cm)
    has_inches = (df.valuenum.fillna('').astype(str).str.lower().str.contains('in') | 
                  df.mimic_label.fillna('').astype(str).str.lower().str.contains('in'))
    
    inch_count = has_inches.sum()
    if inch_count > 0:
        v.loc[has_inches] = np.round(v[has_inches] * 2.54)
    
    return v

# Cleaning function mappings
clean_fns = {
    'Capillary refill rate': clean_crr,
    'Diastolic blood pressure': clean_dbp,
    'Systolic blood pressure': clean_sbp,
    'Fraction inspired oxygen': clean_fio2,
    'Oxygen saturation': clean_o2sat,
    'Glucose': clean_lab,
    'pH': clean_lab,
    'Temperature': clean_temperature,
    'Weight': clean_weight,
    'Height': clean_height
}

def clean_events(events):
    """
    Applies variable-specific cleaning functions to clinical events data.
    
    Iterates through a global dictionary of cleaning functions and applies
    the appropriate cleaning logic to each clinical variable type. Removes
    rows where cleaning results in null values.
    
    Args:
        events (pandas.DataFrame): Clinical events data with 'variable' and 'value' columns
        
    Returns:
        pandas.DataFrame: Cleaned events data with null values removed
        
    Raises:
        NameError: If global clean_fns dictionary is not defined
        KeyError: If required columns are missing

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate global cleaning functions exist
    if 'clean_fns' not in globals():
        raise NameError("clean_events(): Global clean_fns dictionary is not defined")
    
    if not isinstance(clean_fns, dict):
        raise TypeError("clean_events(): Global clean_fns must be a dictionary")
    
    # Validate input data
    if not isinstance(events, pd.DataFrame):
        raise TypeError("clean_events(): events must be a pandas DataFrame")
    
    if 'variable' not in events.columns or 'value' not in events.columns:
        raise KeyError("clean_events(): events must contain 'variable' and 'value' columns")
    
    # Apply cleaning functions for each variable type
    for var_name, clean_fn in clean_fns.items():
        # Find rows for this variable
        var_mask = (events.variable == var_name)
        var_count = var_mask.sum()
        
        if var_count == 0:
            continue  # Skip if no rows for this variable
        
        try:
            # Apply variable-specific cleaning function
            events.loc[var_mask, 'value'] = clean_fn(events[var_mask])

        except Exception as e:
            # Detailed error reporting for debugging
            print(f"clean_events(): ERROR: Failed to clean {var_name} using {clean_fn.__name__}: {e}")
            print(f"  Rows affected: {var_count}")
            print(f"  Sample values: {events.loc[var_mask, 'value'].head().tolist()}")
            raise
    
    # Remove rows with null values after cleaning
    cleaned_events = events.loc[events.value.notnull()]
    
    return cleaned_events

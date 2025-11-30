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
from mimic4benchmark.util import dataframe_from_csv

###############################
# Non-time series preprocessing
###############################

# Global mappings
g_map = {'F': 1, 'M': 2, 'OTHER': 3, '': 0}                                                             # Gender map

e_map = {'ASIAN': 1,
         'BLACK': 2,
         'CARIBBEAN ISLAND': 2,
         'HISPANIC': 3,
         'SOUTH AMERICAN': 3,
         'WHITE': 4,
         'MIDDLE EASTERN': 4,
         'PORTUGUESE': 4,
         'AMERICAN INDIAN': 0,
         'NATIVE HAWAIIAN': 0,
         'UNABLE TO OBTAIN': 0,
         'PATIENT DECLINED TO ANSWER': 0,
         'UNKNOWN': 0,
         'OTHER': 0,
         '': 0}                                                                                         # Ethnicity map

i_map = {'MEDICARE': 1,
         'MEDICAID': 2,
         'PRIVATE': 3,
         'SELF PAY': 4,
         'NO CHARGE': 5,
         'OTHER': 0,
         '': 0}                                                                                         # Insurance map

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

diagnosis_labels = ['I169', 'I509', 'I2510', 'I4891', 'E119', 'N179', 'E785', 'J9690',
'K219', 'N390', 'E7801', 'D649', 'E039', 'J189', 'E872', 'D62', 'J449', 'Z7901', 'R6520',
'F329', 'A419', 'N189', 'J690', 'I129', 'F17200', 'I252', 'Z951', 'E871', 'I214', 'D696',
'I348', 'Z87891', 'Z9861', 'Z794', 'I359', 'I120', 'R6521', 'J918', 'R001', 'G4733', 'J45998',
'I9789', 'E875', 'E870', 'M109', 'I2789', 'J9819', 'I9581', 'I959', 'M810', 'N170', 'R569', 'N186',
'I472', 'I428', 'I200', 'Z86718', 'F419', 'E1342', 'N400', 'E669', 'I2510', 'E876', 'I739', 'E860',
'Z950', 'E861', 'N99821', 'I619', 'D631', 'F05', 'R7881', 'Y848', 'K922', 'R0902', 'Z66', 'Z853',
'I5032', 'Y838', 'A0472', 'K7469', 'A419', 'B182', 'I5033', 'I469', 'J441', 'Z8546', 'F068',
'L89159', 'D509', 'K7030', 'E6601', 'I4892', 'N99841', 'I209', 'F341', 'E46', 'I5022', 'E1140',
'Z8673', 'I5023', 'D638', 'Y832', 'F1010', 'R197', 'R570', 'W19XXXA', 'R339', 'G40909', 'D500',
'T814XXA', 'Z515', 'Y92199', 'R791', 'K766', 'G936', 'K567', 'E1129', 'K762', 'M1990', 'D689',
'E873', 'K8592', 'Z7952', 'T827XXA', 'D72829', 'E11319', 'K5730', '4019', '4280', '41401',
'42731', '25000', '5849', '2724', '51881', '53081', '5990', '2720', '2859', '2449', '486',
'2762', '2851', '496', 'V5861', '99592', '311', '0389', '5859', '5070', '40390', '3051',
'412', 'V4581', '2761', '41071', '2875', '4240', 'V1582', 'V4582', 'V5867', '4241', '40391',
'78552', '5119', '42789', '32723', '49390', '9971', '2767', '2760', '2749', '4168', '5180',
'45829', '4589', '73300', '5845', '78039', '5856', '4271', '4254', '4111', 'V1251', '30000',
'3572', '60000', '27800', '41400', '2768', '4439', '27651', 'V4501', '27652', '99811', '431',
'28521', '2930', '7907', 'E8798', '5789', '79902', 'V4986', 'V103', '42832', 'E8788', '00845',
'5715', '99591', '07054', '42833', '4275', '49121', 'V1046', '2948', '70703', '2809', '5712',
'27801', '42732', '99812', '4139', '3004', '2639', '42822', '25060', 'V1254', '42823', '28529',
'E8782', '30500', '78791', '78551', 'E8889', '78820', '34590', '2800', '99859', 'V667', 'E8497',
'79092', '5723', '3485', '5601', '25040', '570', '71590', '2869', '2763', '5770', 'V5865', '99662',
'28860', '36201', '56210']                                                                                    # Diagnosis labels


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
        lambda s: g_map[s] if s in g_map else g_map['OTHER']
    )}


def transform_ethnicity(ethnicity_series):
    """
    Transforms ethnicity string values to standardized integer labels using a global mapping.
    
    Args:
        ethnicity_series (pandas.Series): Series containing ethnicity values as strings
        
    Returns:
        dict: Dictionary with key 'Ethnicity' containing Series of integer labels
            
    Raises:
        NameError: If global `e_map` is not defined
        ValueError: If `e_map` is invalid or missing 'OTHER' key

    Reviewer:
        Samer A. Mohamed
    """
    
    global e_map
    
    # Validate global mapping
    if 'e_map' not in globals():
        raise NameError("transform_ethnicity(): Global ethnicity mapping 'e_map' is not defined")
    
    if not isinstance(e_map, dict) or 'OTHER' not in e_map:
        raise ValueError("transform_ethnicity(): Global 'e_map' must be a dictionary containing 'OTHER' key")
    
    # Validate input
    if not isinstance(ethnicity_series, pd.Series):
        raise TypeError("transform_ethnicity(): Input must be pandas Series")
    
    # Aggregate ethnicity categories
    def aggregate_ethnicity(ethnicity_str):
        return ethnicity_str.replace(' OR ', '/').split(' - ')[0].split('/')[0]
    
    ethnicity_series = ethnicity_series.apply(aggregate_ethnicity)
    
    # Map values with fallback to OTHER
    return {'Ethnicity': ethnicity_series.fillna('').apply(
        lambda s: e_map[s] if s in e_map else e_map['OTHER']
    )}


def transform_insurance(insurance_series):
    """
    Transforms insurance string values to standardized integer labels using a global mapping.
    
    Args:
        insurance_series (pandas.Series): Series containing insurance values as strings
        
    Returns:
        dict: Dictionary with key 'Insurance' containing Series of integer labels
            
    Raises:
        NameError: If global `i_map` is not defined
        ValueError: If `i_map` is invalid or missing 'OTHER' key

    Developer:
        Samer A. Mohamed
    """
    
    global i_map
    
    # Validate global mapping
    if 'i_map' not in globals():
        raise NameError("transform_insurance(): Global insurance mapping 'i_map' is not defined")
    
    if not isinstance(i_map, dict) or 'OTHER' not in i_map:
        raise ValueError("transform_insurance(): Global 'i_map' must be a dictionary containing 'OTHER' key")
    
    # Validate input
    if not isinstance(insurance_series, pd.Series):
        raise TypeError("transform_insurance(): Input must be pandas Series")
    
    # Aggregate insurance categories
    def aggregate_insurance(insurance_str):
        return insurance_str.replace('-', ' ')
    
    insurance_series = insurance_series.apply(aggregate_insurance)
    
    # Map values with fallback to OTHER
    return {'Insurance': insurance_series.fillna('').apply(
        lambda s: i_map[s] if s in i_map else i_map['OTHER']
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
        return language_str.replace('?', '')
    
    lanuage_series = language_series.apply(aggregate_language)
    
    # Map values with fallback to OTHER
    return {'Language': language_series.fillna('').apply(
        lambda s: l_map[s] if s in l_map else l_map['OTHER']
    )}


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
        lambda s: m_map[s] if s in m_map else m_map['OTHER']
    )}


def extract_diagnosis_labels(diagnoses):
    """
    Extracts diagnosis labels as binary features for each ICU stay.
    
    Args:
        diagnoses (pandas.DataFrame): DataFrame containing diagnosis records
            with columns: stay_id, icd_code
            
    Returns:
        pandas.DataFrame: Binary matrix with stay_id as index and diagnosis 
            labels as columns (1=present, 0=absent)
            
    Raises:
        NameError: If global `diagnosis_labels` is not defined
        KeyError: If required columns are missing from diagnoses DataFrame

    Reviewer:
        Samer A. Mohamed
    """
    
    global diagnosis_labels
    
    # Validate global diagnosis labels
    if 'diagnosis_labels' not in globals():
        raise NameError("extract_diagnosis_labels(): Global diagnosis_labels is not defined")
    
    if not isinstance(diagnosis_labels, list) or not diagnosis_labels:
        raise ValueError("extract_diagnosis_labels(): Global diagnosis_labels must be a non-empty list")
    
    # Validate input DataFrame structure
    if not isinstance(diagnoses, pd.DataFrame):
        raise TypeError("extract_diagnosis_labels(): Input must be pandas DataFrame")
    
    required_columns = ['stay_id', 'icd_code']
    missing_columns = [col for col in required_columns if col not in diagnoses.columns]
    if missing_columns:
        raise KeyError(f"extract_diagnosis_labels(): Missing required columns: {missing_columns}")
    
    # Create binary matrix of diagnoses per stay
    labels = diagnoses[['stay_id', 'icd_code']].drop_duplicates()\
                  .pivot_table(index='stay_id', columns='icd_code', 
                             aggfunc='size', fill_value=0)\
                  .clip(upper=1)  # Convert counts to binary
    
    # Ensure all diagnosis labels are present as columns (the ones that are not detected for the current patient/subject are filled with zeros)
    labels = labels.reindex(columns=labels.columns.union(diagnosis_labels), fill_value=0)
    
    # Select and rename columns
    labels = labels[diagnosis_labels]                                                                         # Reorders the columns to match the predefined diagnosis_labels list order
    return labels.rename(dict(zip(diagnosis_labels, ['Diagnosis ' + d for d in diagnosis_labels])), axis=1)


def assemble_episodic_data(stays):
    """
    Assembles episodic data for ICU stays by combining demographic features.
    
    Args:
        stays (pandas.DataFrame): ICU stays data with columns:
            stay_id, age, los, mortality, gender, ethnicity/race, etc.
            
    Returns:
        pandas.DataFrame: Combined feature matrix with:
            - Index: stay_id
            - Columns: Ethnicity, Gender, Age, Height, Weight, Length of Stay, Mortality, 
                       Language, Marital Status, and Insurance
    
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
    required_stays_columns = ['stay_id', 'hadm_id', 'age', 'los', 'mortality', 'deterioration', 'gender', 'race', 'insurance', 'language', 'marital_status', 'prev_admit']
    missing_stays = [col for col in required_stays_columns if col not in stays.columns]
    if missing_stays:
        raise KeyError(f"assemble_episodic_data(): Missing required columns in stays: {missing_stays}")
    
    # Assemble basic episodic data
    length_of_hospital_stay = (stays.dischtime - stays.admittime).dt.total_seconds() / (24 * 3600.0)
    data = {
        'Icustay': stays.stay_id, 
        'Hospstay': stays.hadm_id,
        'Previous': stays.prev_admit,
        'Age': stays.age, 
        'Length of Hosp Stay': length_of_hospital_stay,
        'Length of ICU Stay': stays.los,
        'Mortality': stays.mortality,
        'Deterioration': stays.deterioration
    }
    
    # Add transformed demographic features
    data.update(transform_gender(stays.gender))
    data.update(transform_ethnicity(stays.race))
    data.update(transform_insurance(stays.insurance))
    data.update(transform_language(stays.language))
    data.update(transform_status(stays.marital_status))
    
    # Initialize missing clinical measurements
    data['Height'] = np.nan
    data['Weight'] = np.nan
    
    # Create DataFrame and set index
    data = pd.DataFrame(data).set_index('Icustay')
    
    # Reorder columns for consistent output
    data = data[['Hospstay', 'Previous', 'Ethnicity', 'Gender', 'Age', 'Insurance', 'Language', 'Status', 'Height', 'Weight', 'Length of Hosp Stay', 'Length of ICU Stay', 'Mortality', 'Deterioration']]
    
    # Return
    return data


def add_hcup_ccs_2015_groups(diagnoses, definitions):
    """
    Maps ICD diagnosis codes to HCUP CCS 2015 clinical categories and benchmark flags.
    
    Args:
        diagnoses (pandas.DataFrame): Diagnosis data with icd_code column
        definitions (dict): HCUP CCS 2015 mapping definitions where:
            key: CCS category ID
            value: dict with 'codes' (list of ICD codes) and 'use_in_benchmark' (bool)
            
    Returns:
        pandas.DataFrame: Original diagnoses with added columns:
            - HCUP_CCS_2015: CCS category ID for each ICD code
            - USE_IN_BENCHMARK: 1 if code should be used in benchmarking, 0 otherwise
    
    Raises:
        KeyError: If required columns or definition structure is invalid
        TypeError: If inputs are not the expected types

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate inputs
    if not isinstance(diagnoses, pd.DataFrame):
        raise TypeError("add_hcup_ccs_2015_groups(): diagnoses must be a pandas DataFrame")
    
    if not isinstance(definitions, dict):
        raise TypeError("add_hcup_ccs_2015_groups(): definitions must be a dictionary")
    
    if 'icd_code' not in diagnoses.columns:
        raise KeyError("add_hcup_ccs_2015_groups(): diagnoses must contain 'icd_code' column")
    
    # Build mapping from ICD codes to CCS categories and benchmark flags
    def_map = {}
    for category_id, category_info in definitions.items():
        if not isinstance(category_info, dict) or 'codes' not in category_info:
            raise ValueError(f"add_hcup_ccs_2015_groups(): Invalid definition structure for category {category_id}")
        
        for icd_code in category_info['codes']:
            def_map[icd_code] = (category_id, category_info['use_in_benchmark'])
    
    # Map ICD codes to CCS categories and benchmark flags
    diagnoses['HCUP_CCS_2015'] = diagnoses['icd_code'].apply(
        lambda c: def_map[c][0] if c in def_map else None
    )
    
    diagnoses['USE_IN_BENCHMARK'] = diagnoses['icd_code'].apply(
        lambda c: int(def_map[c][1]) if c in def_map else None
    )
    
    return diagnoses


def make_phenotype_label_matrix(phenotypes, stays=None):
    """
    Creates a binary matrix of phenotype labels for each ICU stay.
    
    Args:
        phenotypes (pandas.DataFrame): Phenotype data with columns:
            stay_id, HCUP_CCS_2015, USE_IN_BENCHMARK
        stays (pandas.DataFrame, optional): ICU stays data for reindexing
            
    Returns:
        pandas.DataFrame: Binary matrix with:
            - Rows: stay_id (sorted)
            - Columns: HCUP_CCS_2015 categories (sorted) 
            - Values: 1 if phenotype present, 0 otherwise
    
    Raises:
        KeyError: If required columns are missing
        TypeError: If inputs are not the expected types

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input
    if not isinstance(phenotypes, pd.DataFrame):
        raise TypeError("make_phenotype_label_matrix(): phenotypes must be a pandas DataFrame")
    
    required_columns = ['stay_id', 'HCUP_CCS_2015', 'USE_IN_BENCHMARK']
    missing_columns = [col for col in required_columns if col not in phenotypes.columns]
    if missing_columns:
        raise KeyError(f"make_phenotype_label_matrix(): Missing required columns: {missing_columns}")
    
    # Filter to benchmark phenotypes and create binary matrix using crosstab
    benchmark_phenotypes = phenotypes.loc[phenotypes.USE_IN_BENCHMARK > 0]
    matrix = pd.crosstab(
        index=benchmark_phenotypes['stay_id'], 
        columns=benchmark_phenotypes['HCUP_CCS_2015']
    ).clip(upper=1)  # Convert counts to binary (0 or 1)
    
    # Reindex to match provided stays if specified
    if stays is not None:
        if not isinstance(stays, pd.DataFrame) or 'stay_id' not in stays.columns:
            raise TypeError("make_phenotype_label_matrix(): stays must be a DataFrame with 'stay_id' column")
        matrix = matrix.reindex(stays.stay_id.sort_values())
    
    # Ensure consistent sorting and fill missing values
    return matrix.fillna(0).astype(int).sort_index(axis=0).sort_index(axis=1)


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
    columns = [variable_column, 'OUTLIER LOW', 'VALID LOW', 'IMPUTE', 'VALID HIGH', 'OUTLIER HIGH']
    
    # Validate file exists and load data
    if not os.path.exists(fn):
        raise FileNotFoundError(f"read_variable_ranges(): Variable ranges file not found: {fn}")
    
    try:
        var_ranges = pd.read_csv(fn, index_col=None)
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
        'IMPUTE': 'impute',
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

"""
Reviewed on Sat October 18 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

This code defines a number of methods used to handle raw datset csv files and store them in specialized dataframes.

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import csv
import numpy as np
import os
import pandas as pd
from tqdm import tqdm

# Global variables
# ICD-10 codes (MIMIC-IV uses ICD-10)
icd10_patterns = ['A01', 'A022', 'A202', 'A212', 'A221', 'A310', 'A370', 'A371', 'A430', 
'A481', 'B012', 'B052', 'B371', 'B380', 'B381', 'B382', 'B390', 'B391', 'B392', 'B583', 
'B59', 'B778', 'J12', 'J13', 'J14', 'J15', 'J16', 'J17', 'J18', 'J851', 'J852', 'B59']

# ICD-9 codes (for older data or cross-referencing)
icd9_patterns = ['20', '329', '322', '324', '320', '321', '323', '204', '205', '203', 
'212', '221', '48284', '1144', '1145', '1363', '4803', '4809', '4822', '48283', '4830', 
'48289', '48240', '48241', '48242', '48240', '4820', '48232', '4821', '48241', '48242', 
'48282', '1363']

# All codes for critical initial diagnoses
critical_diagnoses_icd10 = ['A01', 'A202', 'A212', 'A221', 'A430', 'A481', 'J851',
'J852', 'J13', 'J14', 'J15']
critical_diagnoses_icd9 = ['48284', '48283', '48232', '204', '205',
'203', '320', '322', '324']

# All codes for cardiac arrest
cardiac_arrest_diagnoses = ['4275', 'I468', 'I469', 'I46', 'I462']

# Critical admission types
critical_admissions = ['EMERGENCY', 'URGENT', 'EW EMER.', 'DIRECT EMER.', 'EW EMER', 
'DIRECT EMER']

# Non critical admission types
non_critical_admissions = ['ELECTIVE', 'OBSERVATION ADMIT', 'SURGICAL SAME DAY ADMISSION',
'DIRECT OBSERVATION', 'EU OBSERVATION', 'AMBULATORY OBSERVATION', 'EU OBSERVATION 2', 
'AMBULATORY SURGERY']


def read_patients_table(path):
    """
    Reads patient demographic data from CSV file.
    
    Args:
        path (str): Path to the patients CSV file
        
    Returns:
        pandas.DataFrame: Patients dataframe with columns:
            - subject_id: Patient identifier
            - gender: Patient gender
            - age: Patient age at reference time
            - dod: Date of death (as datetime)
            
    Raises:
        FileNotFoundError: If the CSV file doesn't exist
        KeyError: If required columns are missing
        ValueError: If date conversion fails
    """
    required_columns = ['subject_id', 'gender', 'anchor_age', 'anchor_year', 'dod']
    
    try:
        # Read only necessary columns for efficiency
        pats = pd.read_csv(path, usecols=required_columns)
        
    except FileNotFoundError:
        raise FileNotFoundError(f"read_patients_table(): Patient data file not found: {path}")
    except ValueError as e:
        # This occurs if usecols references missing columns
        raise KeyError(f"read_patients_table(): Missing required columns in {path}. Required: {required_columns}") from e
    
    # Validate we have all required columns
    missing_cols = set(required_columns) - set(pats.columns)
    if missing_cols:
        raise KeyError(f"read_patients_table(): Missing required columns: {missing_cols}")
    
    # Convert date with error handling
    try:
        pats['dod'] = pd.to_datetime(pats['dod'])
    except Exception as e:
        raise ValueError(f"read_patients_table(): Failed to parse date of death column: {e}")
    
    # Basic data validation: remove entries with no patient ID
    pats = pats[~pats['subject_id'].isna()]

    # Change the age header name
    pats = pats.rename(columns={'anchor_age': 'age'})
    
    print(f"INFO: Successfully loaded {len(pats)} patient records from MIMIC-IV")
    return pats


def read_admissions_table(path):
    """
    Reads hospital admissions data from CSV file.
    
    Args:
        path (str): Path to the admissions CSV file
        
    Returns:
        pandas.DataFrame: Admissions dataframe with columns:
            - subject_id: Patient identifier
            - hadm_id: Hospital admission identifier
            - admittime: Admission datetime
            - dischtime: Discharge datetime  
            - deathtime: Death datetime (if occurred during admission)
            - .... plus other information that vary across datasets
            
    Raises:
        FileNotFoundError: If the CSV file doesn't exist
        KeyError: If required columns are missing
        ValueError: If datetime conversion fails
    """
    # List required columns for dataset-specific processing
    if 'mimic' in path.lower():
        required_columns = ['subject_id', 'hadm_id', 'admittime', 'dischtime', 'deathtime', 'insurance', 'language', 
            'marital_status', 'race', 'admission_type']
    elif 'capai' in path.lower():
        required_columns = ['admission_id', 'episode_diagnoses', 'patient_id', 'admission_date', 'admission_time', 'discharge_date', 
            'discharge_time', 'date_of_death', 'ethnic_origin', 'sex', 'age_at_admission']
    
    try:
        # Read only necessary columns for efficiency
        admits = pd.read_csv(path, usecols=required_columns)
    except FileNotFoundError:
        raise FileNotFoundError(f"read_admissions_table(): Admissions data file not found: {path}")
    except ValueError as e:
        # This occurs if usecols references missing columns
        raise KeyError(f"read_admissions_table(): Missing required columns in {path}. Required: {required_columns}") from e
    
    # Validate we have all required columns
    missing_cols = set(required_columns) - set(admits.columns)
    if missing_cols:
        raise KeyError(f"read_admissions_table(): Missing required columns in the raw file: {missing_cols}")

    # Rename columns to obtain a standardized naming convention across datasets
    mappings = {'admission_id': 'hadm_id',
    'episode_diagnoses': 'icd_code',
    'patient_id': 'subject_id',
    'admission_date': 'admittime',
    'discharge_date': 'dischtime',
    'date_of_death': 'deathtime',
    'ethnic_origin': 'race',
    'ethnicity': 'race',
    'sex': 'gender',
    'age_at_admission': 'age'}
    admits = admits.rename(columns=mappings)
    
    # Convert datetime columns with error handling
    time_date_pairs = [('admission_time', 'admittime'),
        ('discharge_time', 'dischtime'),
        ('death_time', 'deathtime')]
    for col_time, col_date in time_date_pairs:
        try:
            # Convert the original column to pandas datatime format
            admits[col_date] = pd.to_datetime(admits[col_date].astype(str).str.replace('.0', ''), 
                                     errors='coerce')

            # Check if admission and discharge times are supplied separately (some datasets display clock time separately from dates)
            if col_time in admits.columns:
                # Convert time from HHMM format to timedelta and add to date
                admits[col_date] = admits.apply(
                    lambda row: row[col_date] + pd.Timedelta(
                        hours=int(str(row[col_time]).zfill(4)[:2]),
                        minutes=int(str(row[col_time]).zfill(4)[2:4])
                    ) if pd.notna(row[col_date]) and pd.notna(row[col_time]) else row[col_date],
                    axis=1)
                admits = admits.drop(col_time, axis=1)  # Drop the time column as it is already merged with the date column

        except Exception as e:
            raise ValueError(f"read_admissions_table(): Failed to parse {col} column: {e}")

    # Filter out missing and illogical dates
    admits = admits[admits['admittime'].notnull() & admits['dischtime'].notnull() & (admits['admittime']<=admits['dischtime'])]
    
    # Data quality checks and logging
    print(f"INFO: Successfully loaded {len(admits)} admission records from raw admissions file")
    
    return admits


def read_icustays_table(path):
    """
    Read function: Reads the ICU stays csv file and converts datetime columns.

    Args:
        path (str): Path to the ICU stays csv file.

    Returns:
        stays (DataFrame): ICU stays dataframe with datetime columns converted.

    Raises:
        FileNotFoundError: If ICU stays file is not found.
        KeyError: If required datetime columns are missing.
        ValueError: If datetime conversion fails.
    """
    try:
        stays = pd.read_csv(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"read_icustays_table(): ICU stays file not found: {path}")
    
    # Check if required datetime columns exist
    required_columns = ['subject_id', 'hadm_id', 'stay_id', 'intime', 'outtime', 'los']
    missing_columns = [col for col in required_columns if col not in stays.columns]
    if missing_columns:
        raise KeyError(f"read_icustays_table(): Missing required datetime columns: {missing_columns}")
    
    # Convert datetime columns with error handling
    try:
        stays['intime'] = pd.to_datetime(stays['intime'])
        stays['outtime'] = pd.to_datetime(stays['outtime'])
    except Exception as e:
        raise ValueError(f"read_icustays_table(): Failed to convert datetime columns: {e}")

    # Data quality checks and logging
    stays = stays[(stays['intime'].notnull()) & (stays['outtime'].notnull()) & (stays['intime']<=stays['outtime'])]
    
    # Remove duplicate ICU stays: keep only one if identical, remove all if conflicting
    stays = stays.drop_duplicates()  # Remove exact duplicates (keep one)
    
    # Remove all rows with conflicting stay_id (same stay_id but different data)
    conflicting_stays = stays[stays.duplicated(subset=['stay_id'], keep=False)]
    stays = stays[~stays['stay_id'].isin(conflicting_stays['stay_id'])]
    print(f"INFO: Successfully loaded {stays.stay_id.unique().shape[0]} ICU stay records from csv files:")
    
    # Log some basic statistics
    print(f"  - Number of original ICU hospital admissions: {stays.hadm_id.unique().shape[0]}")
    print(f"  - Number of original ICU patients: {stays.subject_id.unique().shape[0]}")
    
    return stays


def read_icd_diagnoses_table(path_to_description, path_to_diagnoses):
    """
    Read function: Reads ICD (international code for diagnosis) codes and descriptions, then merges them with patient diagnosis records.

    Args:
        path_to_description (str): Path to the ICD codes description file (d_icd_diagnoses.csv).
        path_to_diagnoses (str): Path to the patient diagnoses file (diagnoses_icd.csv).

    Returns:
        diagnoses (DataFrame): Merged dataframe containing patient diagnoses with code descriptions.

    Raises:
        FileNotFoundError: If either data file is not found.
        KeyError: If required columns are missing from either file.

    Reviewer:
        Samer A. Mohamed.
    """
    
    try:
        # Read the ICD codes description file and keep only relevant columns
        codes = pd.read_csv(path_to_description)
    except FileNotFoundError:
        raise FileNotFoundError(f"read_icd_diagnoses_table(): ICD codes description file not found: {path_to_description}")
    
    # Check if required columns exist in codes file
    if not all(col in codes.columns for col in ['icd_code', 'long_title']):
        raise KeyError(f"read_icd_diagnoses_table(): Missing required columns in ICD codes file. Required: ['icd_code', 'long_title']")
    
    codes = codes[['icd_code', 'long_title']]                                                                       # Updated dataframe with specific header columns

    try:
        # Read the patient diagnoses file
        diagnoses = pd.read_csv(path_to_diagnoses)
    except FileNotFoundError:
        raise FileNotFoundError(f"read_icd_diagnoses_table(): Patient diagnoses file not found: {path_to_diagnoses}")
    
    # Check if required columns exist in diagnoses file  
    required_diagnoses_cols = ['subject_id', 'hadm_id', 'seq_num', 'icd_code']
    missing_diagnoses_cols = [col for col in required_diagnoses_cols if col not in diagnoses.columns]
    if missing_diagnoses_cols:
        raise KeyError(f"read_icd_diagnoses_table(): Missing required columns in diagnoses file: {missing_diagnoses_cols}")

    # Merge the patient diagnoses with code descriptions using inner join
    diagnoses = diagnoses.merge(codes, how='inner', on='icd_code')                                                  # Inner join ensures only matching codes are kept

    # Convert key identifier columns to integer type for consistency
    diagnoses[['subject_id', 'hadm_id', 'seq_num']] = diagnoses[['subject_id', 'hadm_id', 'seq_num']].astype(int)   # Ensure IDs are integers, not strings

    return diagnoses


def estimate_row_count(file_path):
    """
    Row count estimation function: Estimates row count using file size and sampling for extremely large csv files.

    Args:
        file_path (str): Path to the large file.

    Returns:
        estimated_rows (int): Estimated number of rows.

    Raises:
        FileNotFoundError: If the file does not exist.
        PermissionError: If lacking permissions to read the file.
        ValueError: If the file is empty, too small, or cannot be estimated.
        UnicodeDecodeError: If the file encoding is not compatible.

    Developer:
        Samer A. Mohamed.
    """
    try:
        # Check if file exists and get size
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"estimate_row_count(): File not found: {file_path}")
        
        file_size = os.path.getsize(file_path)
        
        # Check for empty file
        if file_size == 0:
            raise ValueError("estimate_row_count(): File is empty")
            
    except OSError as e:
        raise PermissionError(f"estimate_row_count(): Cannot access file: {e}")

    try:
        # Read samples with encoding fallback
        with open(file_path, 'r', encoding='utf-8') as f:
            header = f.readline()
            
            # Check if file has any data beyond header
            if file_size == len(header):
                raise ValueError("estimate_row_count(): File contains only header, no data rows")
            
            sample_rows = []
            for i, line in enumerate(f):
                if i >= 100:  # Sample 100 rows
                    break
                sample_rows.append(line)
                
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            with open(file_path, 'r', encoding='latin-1') as f:
                header = f.readline()
                sample_rows = []
                for i, line in enumerate(f):
                    if i >= 100:
                        break
                    sample_rows.append(line)
        except UnicodeDecodeError:
            raise UnicodeDecodeError("estimate_row_count(): File encoding not supported (tried UTF-8 and Latin-1)")

    # Validate we got enough samples
    if not sample_rows:
        raise ValueError("estimate_row_count(): No data rows found to sample")
    
    if len(sample_rows) < 10:  # Require minimum samples for reliable estimate
        print(f"Warning from estimate_row_count(): Only {len(sample_rows)} rows sampled - estimate may be inaccurate")
    
    try:
        # Calculate average row size (excluding header)
        avg_row_size = sum(len(line) for line in sample_rows) / len(sample_rows)
        
        # Estimate total rows: (total_size - header_size) / avg_row_size
        header_size = len(header)
        estimated_rows = int((file_size - header_size) / avg_row_size)
        
        # Sanity check - estimated rows should be at least sampled rows
        if estimated_rows < len(sample_rows):
            raise ValueError(f"estimate_row_count(): Estimation implausible: {estimated_rows} < sampled {len(sample_rows)}")
            
        return max(estimated_rows, len(sample_rows))  # Return at least the sampled count
        
    except ZeroDivisionError:
        raise ValueError("estimate_row_count(): Cannot estimate: average row size is zero (empty or corrupt data)")


def read_events_table_by_row(table_path):
    """
    Generator function: Reads large event tables row by row for memory efficiency.
    
    Args:
        table_path (str): Full path to the CSV table file.
    
    Yields:
        tuple: (row_dict, current_row_number, total_estimated_rows) for each row
    
    Raises:
        FileNotFoundError: If the table file does not exist.
        ValueError: If the file cannot be read as CSV.

    Reviewer:
        Samer A. Mohamed.
    """
    # Validate file existence first
    if not os.path.exists(table_path):
        raise FileNotFoundError(f"read_events_table_by_row() function: Table file not found: {table_path}")
    
    # Estimate row count with error handling
    try:
        nb_rows_est = estimate_row_count(table_path)
    except Exception as e:
        print(f"Warning from read_events_table_by_row() function: Could not estimate row count: {e}. Progress tracking disabled.")
        nb_rows_est = 0  # Fallback value
    
    # Use context manager for safe file handling
    try:
        with open(table_path, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            
            # Validate CSV structure
            if not reader.fieldnames:
                raise ValueError(f"read_events_table_by_row() function: File appears to be empty or not a valid CSV: {table_path}")
            
            for i, row in enumerate(reader):
                # Ensure 'stay_id' field exists with consistent handling
                row['stay_id'] = row.get('stay_id', '')
                
                yield row, i, nb_rows_est
                
    except UnicodeDecodeError:
        # Try with different encoding if UTF-8 fails
        with open(table_path, 'r', encoding='latin-1') as file:
            reader = csv.DictReader(file)
            for i, row in enumerate(reader):
                row['stay_id'] = row.get('stay_id', '')
                yield row, i, nb_rows_est


def count_icd_codes(diagnoses, output_path=None):
    """
    Count function: Counts frequency of each ICD diagnosis code in the dataset.
    
    Args:
        diagnoses: DataFrame with columns ['icd_code', 'long_title', 'stay_id']
        output_path: Optional path to save results as CSV
    
    Returns:
        DataFrame with columns ['icd_code', 'long_title', 'COUNT'] sorted by frequency

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Group the diagnoses dataframe by both ICD code and its description
    # This ensures each unique code-description pair is treated as a separate group
    code_counts = (diagnoses.groupby(['icd_code', 'long_title'])
                   
                   # .size() counts the number of rows in each group
                   # This gives us how many times each ICD code appears in the dataset
                   .size()
                   
                   # Reset the index to convert the grouped result back to a normal DataFrame
                   # The groupby operation makes 'icd_code' and 'long_title' the index,
                   # reset_index() moves them back to regular columns
                   .reset_index(name='COUNT')
                   
                   # Sort the results by COUNT in descending order (most frequent first)
                   # This makes it easy to see the most common diagnoses at the top
                   .sort_values('COUNT', ascending=False))
    
    # If an output path is provided, save the results to a CSV file
    # index=False prevents pandas from adding an extra index column
    if output_path:
        code_counts.to_csv(output_path, index=False)
    
    # Return the sorted frequency table
    # This allows the caller to use the results for further analysis
    return code_counts


def remove_icustays_with_transfers(stays):
    """
    Stay filter function: Filters ICU stays to remove patients transferred between different care units.
    
    This ensures analysis is performed only on patients who completed their entire
    ICU stay in a single care unit, avoiding complexity from intra-ICU transfers.
    
    Args:
        stays (DataFrame): ICU stays data with columns including:
            - first_careunit: Initial ICU care unit
            - last_careunit: Final ICU care unit  
            - subject_id, hadm_id, stay_id, intime, outtime, los
    
    Returns:
        DataFrame: Filtered stays with selected columns, containing only patients
                  who stayed in the same care unit throughout their ICU stay.
    
    Raises:
        KeyError: If required columns are missing from the input DataFrame.

    Reviewer:
        Samer A. Mohamed.
    """
    # Validate that required columns exist
    required_columns = ['first_careunit', 'last_careunit', 'subject_id', 'hadm_id', 
                       'stay_id', 'intime', 'outtime', 'los']
    missing_columns = [col for col in required_columns if col not in stays.columns]
    if missing_columns:
        raise KeyError(f"remove_icustays_with_transfers() function: Missing required columns: {missing_columns}")
    
    # Store original count for reporting
    original_count = len(stays)
    
    # Filter: Keep only stays where the patient was not transferred between care units
    # This removes patients with complex ICU courses involving multiple units
    same_unit_stays = stays[stays['first_careunit'] == stays['last_careunit']]
    
    # Calculate statistics for reporting
    filtered_count = len(same_unit_stays)
    transferred_count = original_count - filtered_count
    
    # Report filtering results
    print(f"INFO: ICU stays filtering results (1 stay only allowed):")
    
    # Select and return only the essential columns for analysis
    # We keep 'last_careunit' since it represents the unit for the entire stay
    result_columns = ['subject_id', 'hadm_id', 'stay_id', 'last_careunit', 'intime', 'outtime', 'los']
    result = same_unit_stays[result_columns]

    print(f"  - Number of filtered single ICU stays: {results.stay_id.unique().shape[0]}")
    print(f"  - Number of filtered single ICU hospital admissions: {result.hadm_id.unique().shape[0]}")
    print(f"  - Number of filtered single ICU patients: {result.subject_id.unique().shape[0]}")
    
    return result


def merge_on_subject(table1, table2):
    """
    Merge function: Combines two tables using subject_id as the key with an inner join.

    Args:
        table1 (DataFrame): First table containing subject_id column.
        table2 (DataFrame): Second table containing subject_id column.

    Returns:
        DataFrame: Merged table containing only subjects present in both input tables.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Perform an inner join merge on the subject_id column
    # - how='inner': Keep only rows where subject_id exists in BOTH tables
    # - on=['subject_id']: Use subject_id as the key for merging both tables
    # This ensures we only include patients that have records in both datasets
    table1_clean = table1.dropna(subset=['subject_id'])
    table2_clean = table2.dropna(subset=['subject_id'])
    return table1_clean.merge(table2_clean, how='inner', on=['subject_id'])


def merge_on_subject_admission(table1, table2):
    """
    Merge function: Combines two tables using both subject_id and hadm_id as composite keys with an inner join.

    Args:
        table1 (DataFrame): First table containing subject_id and hadm_id columns.
        table2 (DataFrame): Second table containing subject_id and hadm_id columns.

    Returns:
        DataFrame: Merged table containing only subject-admission pairs present in both input tables.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Perform an inner join merge using both subject_id and hadm_id as composite keys
    # - how='inner': Keep only rows where BOTH subject_id AND hadm_id match in both tables
    # - left_on/right_on: Explicitly specify the key columns from each table
    # This ensures we only include specific hospital admissions that have records in both datasets
    # Useful for linking patient admission-level data across different clinical tables
    # Remove rows with missing subject_id or hadm_id
    table1_clean = table1.dropna(subset=['subject_id', 'hadm_id'])
    table2_clean = table2.dropna(subset=['subject_id', 'hadm_id'])
    return table1_clean.merge(table2_clean, how='inner', on=['subject_id', 'hadm_id'])


def filter_stays_on_age(stays, min_age=16, max_age=120):
    """
    Filters stays based on patient age range.
    
    Commonly used to:
    - Restrict to adult population (min_age=16)
    - Study geriatric patients (min_age=65)
    - Focus on specific age groups for clinical research

    Args:
        stays (DataFrame): Stays data containing age column.
        min_age (float): Minimum age in years to include.
        max_age (float): Maximum age in years to include.

    Returns:
        DataFrame: Filtered stays containing only patients within age criteria.

    Raises:
        KeyError: If 'age' column is missing.
        ValueError: If min_age > max_age or ages are negative.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Validate input parameters
    if min_age > max_age:
        raise ValueError(f"filter_stays_on_age(): min_age ({min_age}) cannot be greater than max_age ({max_age})")
    
    if min_age < 0 or max_age < 0:
        raise ValueError("filter_stays_on_age(): Age values cannot be negative")
    
    # Validate that required column exists
    if 'age' not in stays.columns:
        raise KeyError("filter_stays_on_age(): Required column 'age' not found in stays data")
    
    # Store original statistics for reporting
    original_count = len(stays)
    original_age_range = (stays['age'].min(), stays['age'].max())
    
    # Filter stays based on age criteria
    age_mask = (~stays['age'].isna()) & (stays['age'] >= min_age) & (stays['age'] <= max_age)
    filtered_stays = stays[age_mask]

    # Data quality checks and logging
    print(f"INFO: Successfully filtered hospital admissions based on patient's age")
    
    # Log some basic statistics
    print(f"INFO: Age limiting report ({min_age}:{max_age}):")
    if 'stay_id' in filtered_stays:
        print(f"  - Number of age-filtered ICU stays: {filtered_stays.stay_id.unique().shape[0]}")
    print(f"  - Age-filtered corresponding hospital admissions: {filtered_stays.hadm_id.unique().shape[0]}")
    print(f"  - Age-filtered corresponding patients: {filtered_stays.subject_id.unique().shape[0]}")
    
    return filtered_stays


def add_inhospital_mortality(stays, post_duration, col_name):
    """
    Identifies patients who died during hospital admission (or shortly after) using multiple death indicators.
    
    Uses both date of death (DOD, if available) and hospital-recorded death time to capture 
    in-hospital mortality events that occurred between admission and discharge.

    Args:
        stays (DataFrame): Stays data containing:
            - admittime: Hospital admission datetime
            - dischtime: Hospital discharge datetime  
            - dod: Date of death (may be null or doesn't exist, depending on the dataset)
            - deathtime: Hospital-recorded death datetime (may be null)
        post_duration (int): Post-discharge mortality window in days
        col_name (string): Mortality column name

    Returns:
        DataFrame: Stays with added mortality_inhospital flag (1=died, 0=survived).

    Raises:
        KeyError: If required time columns are missing.
        ValueError: If datetime columns cannot be compared properly.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Validate required columns exist
    required_columns = ['admittime', 'dischtime', 'deathtime']
    missing_columns = [col for col in required_columns if col not in stays.columns]
    if missing_columns:
        raise KeyError(f"add_inhospital_mortality(): Missing required time columns: {missing_columns}")
    
    # Ensure datetime columns are properly formatted
    for col in required_columns:
        if not pd.api.types.is_datetime64_any_dtype(stays[col]):
            raise ValueError(f"add_inhospital_mortality(): Column '{col}' must be datetime type")
    
    # Method 1: Check death using official date of death (DOD)
    # Patient died in hospital if DOD exists and falls within admission period (or shortly after)
    if 'dod' in stays.columns:
        death_by_dod = (stays['dod'].notnull() & 
                    (stays['admittime'] <= stays['dod']) & 
                    (stays['dischtime']+pd.Timedelta(days=post_duration) >= stays['dod']))
    
    # Method 2: Check death using hospital-recorded death time
    # Some deaths may be recorded in hospital system but not in DOD
    death_by_deathtime = (stays['deathtime'].notnull() & 
                         (stays['admittime'] <= stays['deathtime']) & 
                         (stays['dischtime']+pd.Timedelta(days=post_duration) >= stays['deathtime']))
    
    # Combine both methods - patient died if either condition is true
    if 'dod' in stays.columns:
        in_hospital_mortality = death_by_dod | death_by_deathtime
    else:
        in_hospital_mortality = death_by_deathtime
    
    # Convert boolean results to integer (1 for death, 0 for survival)
    # This format is preferred for machine learning and statistical analysis
    stays[col_name] = in_hospital_mortality.astype(int)
    
    return stays


def add_inunit_mortality_to_icustays(stays, post_duration):
    """
    Identifies patients who died during or shortly after their ICU stay using multiple death indicators.
    
    Uses both date of death (DOD) and hospital-recorded death time to capture 
    mortality events that occurred specifically between ICU admission and discharge.
    This is more specific than in-hospital mortality as it focuses on ICU-level outcomes.

    Args:
        stays (DataFrame): ICU stays data containing:
            - intime: ICU admission datetime
            - outtime: ICU discharge datetime  
            - dod: Date of death (may be null)
            - deathtime: Hospital-recorded death datetime (may be null)
        post_duration (int): Post-discharge mortality window in days

    Returns:
        DataFrame: ICU stays with added mortality_inunit flag (1=died in ICU, 0=survived ICU).

    Raises:
        KeyError: If required time columns are missing.
        ValueError: If datetime columns cannot be compared properly.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Validate required columns exist
    required_columns = ['intime', 'outtime', 'dod', 'deathtime']
    missing_columns = [col for col in required_columns if col not in stays.columns]
    if missing_columns:
        raise KeyError(f"add_inunit_mortality_to_icustays(): Missing required time columns: {missing_columns}")
    
    # Ensure datetime columns are properly formatted
    for col in required_columns:
        if not pd.api.types.is_datetime64_any_dtype(stays[col]):
            raise ValueError(f"Column '{col}' must be datetime type")
    
    # Method 1: Check death using official date of death (DOD)
    # Patient died in ICU if DOD exists and falls within ICU stay period
    death_by_dod = (stays['dod'].notnull() & 
                   (stays['intime'] <= stays['dod']) & 
                   (stays['outtime']+pd.Timedelta(days=post_duration) >= stays['dod']))
    
    # Method 2: Check death using hospital-recorded death time
    # Some ICU deaths may be recorded in hospital system but not in DOD
    death_by_deathtime = (stays['deathtime'].notnull() & 
                         (stays['intime'] <= stays['deathtime']) & 
                         (stays['outtime']+pd.Timedelta(days=post_duration) >= stays['deathtime']))
    
    # Combine both methods - patient died in ICU (or shortly after) if either condition is true
    in_unit_mortality = death_by_dod | death_by_deathtime
    
    # Convert boolean results to integer (1 for ICU death, 0 for ICU survival)
    # This format is preferred for machine learning and statistical analysis
    stays['mortality_inunit'] = in_unit_mortality.astype(int)
    
    return stays

def filter_hosp_stay_duration(stays, min_duration_hrs, max_duration_days):
    """
    Filter out hospital stays lasting more than a specific duration.
    
    Uses hospital-recorded admit time and disch time to filter stays.

    Args:
        stays (DataFrame): Stays data containing:
            - admittime: Hospital admission datetime
            - dischtime: Hospital discharge datetime  
        min_duration_hrs (int): Min stay duration in hours
        max_duration_days (int): Max. stay duration in days

    Returns:
        DataFrame: Filtered stays.

    Raises:
        KeyError: If required time columns are missing.
        ValueError: If datetime columns cannot be compared properly.

    Developer:
        Samer A. Mohamed.
    """
    
    # Validate required columns exist
    required_columns = ['admittime', 'dischtime']
    missing_columns = [col for col in required_columns if col not in stays.columns]
    if missing_columns:
        raise KeyError(f"filter_hosp_stay_duration(): Missing required time columns: {missing_columns}")
    
    # Ensure datetime columns are properly formatted
    for col in required_columns:
        if not pd.api.types.is_datetime64_any_dtype(stays[col]):
            raise ValueError(f"Column '{col}' must be datetime type")
    
    # Remove stays the do not lie within hospital stay limits
    duration_hours = (stays['dischtime'] - stays['admittime']).dt.total_seconds() / 3600
    filtered_stays = stays[(duration_hours <= max_duration_days*24.0) & \
        (duration_hours > min_duration_hrs)]

    # Data quality checks and logging
    print(f"INFO: Successfully filtered hospital admissions based on duration")
    
    # Log some basic statistics
    if 'stay_id' in filtered_stays:
        print(f"  - Number of duration-filtered ICU stays: {filtered_stays.stay_id.unique().shape[0]}")
    print(f"  - Number of duration-filtered corresponding hospital admissions: {filtered_stays.hadm_id.unique().shape[0]}")
    print(f"  - Number of duration-filtered corresponding patients: {filtered_stays.subject_id.unique().shape[0]}")
    
    return filtered_stays


def filter_admissions_on_nb_icustays(stays, min_nb_stays=1, max_nb_stays=1):
    """
    Filters hospital admissions based on the number of ICU stays per admission.
    
    Useful for study designs requiring specific patient pathways:
    - min_nb_stays=1, max_nb_stays=1: Single ICU stay admissions (most common)
    - min_nb_stays=2, max_nb_stays=2: Readmissions to ICU during same hospital stay
    - min_nb_stays=1, max_nb_stays=np.inf: All admissions with at least one ICU stay

    Args:
        stays (DataFrame): ICU stays data containing hadm_id and stay_id columns.
        min_nb_stays (int): Minimum number of ICU stays required per admission.
        max_nb_stays (int): Maximum number of ICU stays allowed per admission.

    Returns:
        DataFrame: Filtered ICU stays containing only admissions meeting the stay count criteria.

    Raises:
        KeyError: If required columns are missing.
        ValueError: If min_nb_stays > max_nb_stays.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Validate input parameters
    if min_nb_stays > max_nb_stays:
        raise ValueError(f"filter_admissions_on_nb_icustays(): min_nb_stays ({min_nb_stays}) cannot be greater than max_nb_stays ({max_nb_stays})")
    
    # Validate required columns exist
    if 'hadm_id' not in stays.columns or 'stay_id' not in stays.columns:
        raise KeyError("filter_admissions_on_nb_icustays(): Missing required columns: 'hadm_id' and 'stay_id' are required")
    
    # Store original statistics for reporting
    original_admissions = stays['hadm_id'].nunique()
    original_stays = len(stays)
    
    # Count number of ICU stays per hospital admission
    stays_per_admission = stays.groupby('hadm_id').size().reset_index(name='stay_count')
    
    # Filter admissions based on stay count criteria
    valid_admissions = stays_per_admission[
        (stays_per_admission['stay_count'] >= min_nb_stays) & 
        (stays_per_admission['stay_count'] <= max_nb_stays)
    ][['hadm_id']]
    
    # Keep only stays from the filtered admissions using inner join
    filtered_stays = stays.merge(valid_admissions, on='hadm_id', how='inner')

    # Data quality checks and logging
    print(f"INFO: Successfully filtered hospital admissions based on number of ICU stays per admission")
    
    # Log some basic statistics
    print(f"  - Number of filtered ICU stays: {filtered_stays.stay_id.unique().shape[0]}")
    print(f"  - Number of filtered ICU hospital admissions: {filtered_stays.hadm_id.unique().shape[0]}")
    print(f"  - Number of filtered ICU patients: {filtered_stays.subject_id.unique().shape[0]}")
    
    return filtered_stays


def filter_diagnoses_on_stays(diagnoses, stays):
    """
    Diagnosis filtering function: Filters diagnoses to include only those associated with ICU stays.

    Args:
        diagnoses (DataFrame): Patient diagnoses data containing subject_id and hadm_id columns.
        stays (DataFrame): ICU stays data containing subject_id, hadm_id, and stay_id columns.

    Returns:
        DataFrame: Filtered diagnoses containing only diagnoses from patients with ICU stays.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Extract unique subject-admission pairs from ICU stays data
    # drop_duplicates() ensures each hospital admission is counted only once
    stay_admissions = stays[['subject_id', 'hadm_id', 'stay_id']].drop_duplicates()
    
    # Perform inner join to keep only diagnoses that match ICU stays
    # This removes diagnoses from hospital admissions without ICU stays
    filtered_diagnoses = diagnoses.merge(stay_admissions, how='inner',
                                        left_on=['subject_id', 'hadm_id'], 
                                        right_on=['subject_id', 'hadm_id'])
    
    return filtered_diagnoses


def pneumonia_handler_using_admits_with_EWS(stays):
    """
    Stays filtering function: Filters stays to include only respiratory and adds resipratory deterioration & cardiac arrest to the df.

    Args:
        stays (DataFrame): Patient stays data containing subject_id and hadm_id columns.

    Returns:
        DataFrame: Filtered stays containing only diagnoses from patients with respiratory conditions, plus deterioration and cardiac arrest labels.

    Developer:
        Samer A. Mohamed.
    """

    def contains_target_icd(icd_string):
        """Inner function accessing outer patterns"""
        if pd.isna(icd_string):
            return False
        
        codes = str(icd_string).replace('||', ',').split(',')
        
        for code in codes:
            code_clean = code.strip()
            if not code_clean:
                continue
            
            # Remove dots from input code
            code_no_dot = code_clean.replace('.', '')
            
            # Check ICD-10
            if icd10_patterns and any(code_no_dot.startswith(p) for p in icd10_patterns):
                return True
            
            # Check ICD-9
            if icd9_patterns and code_no_dot in icd9_patterns:
                return True
        
        return False

    # Filter for respiratory diagnoses
    stays['icd_code'] = stays['icd_code'].str.strip().str.upper()
    respiratory_mask = stays['icd_code'].apply(contains_target_icd)
    filtered_stays = stays[respiratory_mask].copy()

    # Compute respiratory deterioration based on three conditions
    cond1 = (filtered_stays['deathtime'].notna()) & ((filtered_stays['deathtime']-pd.Timedelta(days=1)) <= filtered_stays['admittime']) # Death within 24 hours
    cond2 = (filtered_stays['init_ews'].astype(int)<=6) & (filtered_stays.mortality_inhospital) # Non critical initial state but eventual death
    cond3 = (filtered_stays['icd_code'].str.strip().str.upper().str.replace('.', '').str.contains('I46', na=False)) # Cardiac arrest instance

    # Deterioration label assigned
    deterioration_mask = (cond1) | (cond2) | (cond3) # Deterioration boolean mask
    cardiac_mask = cond3                             # Cardiac arrest boolean mask
    filtered_stays['deterioration'] = 0
    filtered_stays['arrest'] = 0
    filtered_stays.loc[deterioration_mask, 'deterioration'] = 1
    filtered_stays.loc[cardiac_mask, 'arrest'] = 1

    # Data quality checks and logging
    print(f"INFO: Successfully filtered hospital admissions based on particular diagnoses")
    
    # Log some basic statistics
    print(f"  - Number of diagnosis-filtered stays' hospital admissions: {filtered_stays.hadm_id.unique().shape[0]}")
    print(f"  - Number of diagnosis-filtered stay patients: {filtered_stays.subject_id.unique().shape[0]}")
    
    return filtered_stays

def pneumonia_handler_using_stays_and_diagnoses(stays, diagnoses):
    """
    Stays filtering function: Filters stays to include only respiratory and adds resipratory deterioration to the df.

    Args:
        stays (DataFrame): Patient stays data containing subject_id and hadm_id columns.
        diagnoses (DataFrame): Patient diagnoses data containing subject_id and hadm_id columns.

    Returns:
        DataFrame: Filtered stays containing only diagnoses from patients with respiratory conditions, plus deterioration label.

    Developer:
        Samer A. Mohamed.
    """

    # Filter for respiratory diagnoses
    diagnoses['icd_code'] = diagnoses['icd_code'].str.strip().str.upper()
    respiratory_mask = (diagnoses['icd_code'].notna() & (
            diagnoses['icd_code'].str.startswith(tuple(icd10_patterns)) |
            diagnoses['icd_code'].isin(tuple(icd9_patterns))
        )
    )

    # Associated hospital admissions
    filtered_hosp_admit = diagnoses.loc[respiratory_mask, 'hadm_id']

    # Filter the stays
    filtered_stays = stays[stays['hadm_id'].isin(filtered_hosp_admit)]

    # Perform inner join to keep only stays that match diagnoses
    filtered_stays = filtered_stays.merge(diagnoses, how='inner',
                                        left_on=['subject_id', 'hadm_id'], 
                                        right_on=['subject_id', 'hadm_id'])

    # Compute respiratory deterioration based on three conditions
    cond1 = (filtered_stays['deathtime'].notna()) & ((filtered_stays['deathtime']-pd.Timedelta(days=1)) <= filtered_stays['admittime']) # Death within 24 hours
    if 'dod' in filtered_stays.columns:
        cond1 = cond1 | ((filtered_stays['dod'].notna()) & ((filtered_stays['dod']-pd.Timedelta(days=1)) <= filtered_stays['admittime'])) # Special case if DOD column exists
    hosp_admits_with_nc_diagnoses = filtered_stays.loc[(~filtered_stays['icd_code'].isin(critical_diagnoses_icd9)) & (~filtered_stays['icd_code'].str.startswith(tuple(critical_diagnoses_icd10))) & \
        (filtered_stays['seq_num'] == 1), 'hadm_id'] # Hospital admissions with no critical diagnoses
    non_critical_initial_diagnosis = filtered_stays['hadm_id'].isin(hosp_admits_with_nc_diagnoses)
    cond2 = ((filtered_stays['admission_type'].isin(non_critical_admissions)) & (filtered_stays['mortality_inhospital'])) | \
    ((filtered_stays['admission_type'].isin(critical_admissions)) & (filtered_stays['mortality_inhospital']) & (non_critical_initial_diagnosis)) # Non critical initial state but eventual death
    hosp_admits_with_cardiac_arrest = filtered_stays.loc[(filtered_stays['icd_code'].isin(cardiac_arrest_diagnoses)) \
        , 'hadm_id'] # Hospital admissions with cardiac arrests incident
    cond3 = filtered_stays['hadm_id'].isin(hosp_admits_with_cardiac_arrest) # Cardiac arrest incident during hospitalization
    deterioration_mask = (cond1) | (cond2) | (cond3) # Deterioration boolean mask
    filtered_stays['deterioration'] = 0
    filtered_stays.loc[deterioration_mask, 'deterioration'] = 1

    # Data quality checks and logging
    print(f"INFO: Successfully filtered hospital admissions based on particular diagnoses")
    
    # Log some basic statistics
    print(f"  - Number of diagnosis-filtered ICU stays: {filtered_stays.stay_id.unique().shape[0]}")
    print(f"  - Number of diagnosis-filtered ICU hospital admissions: {filtered_stays.hadm_id.unique().shape[0]}")
    print(f"  - Number of diagnosis-filtered ICU patients: {filtered_stays.subject_id.unique().shape[0]}")
    
    return filtered_stays


def break_up_stays_by_subject(stays, output_path, subjects=None):
    """
    Partitions stays data into individual subject directories for distributed processing.
    
    Creates a folder structure where each patient has their own directory containing
    their stay records sorted chronologically. This is useful for:
    - Patient-level analysis pipelines
    - Distributed computing across patients
    - Data organization and management

    Args:
        stays (DataFrame): Stays data containing:
            - subject_id: Patient identifier
            - intime: Admission datetime (for sorting)
            - Other stay-related columns
        output_path (str): Root directory where subject folders will be created.
        subjects (array-like): Specific subject IDs to process. If None, processes all subjects.

    Returns:
        None: Creates directory structure and CSV files for each subject.

    Raises:
        KeyError: If required columns are missing.
        OSError: If output_path cannot be created or accessed.
        ValueError: If stays DataFrame is empty.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Validate input data
    if stays.empty:
        raise ValueError("Stays DataFrame is empty - no data to partition")
    
    required_columns = ['subject_id', 'intime']
    missing_columns = [col for col in required_columns if col not in stays.columns]
    if missing_columns:
        raise KeyError(f"break_up_stays_by_subject(): Missing required columns in stays: {missing_columns}")
    
    # Create output directory if it doesn't exist
    try:
        os.makedirs(output_path, exist_ok=True)
    except OSError as e:
        raise OSError(f"break_up_stays_by_subject(): Cannot create output directory {output_path}: {e}")
    
    # Determine which subjects to process
    subjects_to_process = stays['subject_id'].unique() if subjects is None else subjects
    total_subjects = len(subjects_to_process)
    
    if total_subjects == 0:
        print("Warning from break_up_stays_by_subject(): No subjects to process")
        return
    
    print(f"INFO: Partitioning ICU stays by subject:")
    print(f"  - Total subjects to process: {total_subjects}")
    print(f"  - Output directory: {output_path}")
    
    # Process each subject with progress bar and error handling
    for subject_id in tqdm(subjects_to_process, total=total_subjects, 
                          desc='Partitioning stays by subject'):
        try:
            # Create subject-specific directory
            subject_dir = os.path.join(output_path, str(subject_id))
            os.makedirs(subject_dir, exist_ok=True)
            
            # Filter and sort stays for current subject
            subject_stays = stays[stays['subject_id'] == subject_id].copy()
            subject_stays = subject_stays.sort_values(by='intime')  # Chronological order

            # Add the number of previous hospital admissions as a feature
            hosp_change = (subject_stays['hadm_id'] != subject_stays['hadm_id'].shift()).astype(int)
            hosp_change.iloc[0] = 0  # Hospital admission change event yields 1 at change index
            subject_stays['prev_admit'] = np.cumsum(hosp_change!=0)

            # Adjust age based on anchor year
            subject_stays['age'] = subject_stays['age'] + (subject_stays['admittime'].dt.year - subject_stays['anchor_year'])

            # For stay_id duplicates, keep only the first instance
            subject_stays = subject_stays.drop(['seq_num', 'icd_code', 'icd_version', 'long_title'], axis=1).drop_duplicates(subset='stay_id', keep='first')
            
            # Save to subject's stays.csv file
            output_file = os.path.join(subject_dir, 'stays.csv')
            subject_stays.to_csv(output_file, index=False)
            
        except Exception as e:
            print(f"Warning from break_up_stays_by_subject(): Failed to process subject {subject_id}: {e}")
            continue


def break_up_diagnoses_by_subject(diagnoses, output_path, subjects=None):
    """
    Partitions patient diagnoses data into individual subject directories.
    
    Creates a folder structure where each patient has their own directory containing
    their diagnosis records sorted by ICU stay and diagnosis sequence. This enables:
    - Patient-level diagnosis analysis
    - Integration with stay data in the same directory structure
    - Efficient processing of diagnosis data per patient

    Args:
        diagnoses (DataFrame): Patient diagnoses data containing:
            - subject_id: Patient identifier
            - stay_id: ICU stay identifier (for sorting)
            - seq_num: Diagnosis sequence number (for sorting)
            - Other diagnosis-related columns (icd_code, long_title, etc.)
        output_path (str): Root directory where subject folders will be created.
        subjects (array-like): Specific subject IDs to process. If None, processes all subjects.

    Returns:
        None: Creates directory structure and CSV files for each subject.

    Raises:
        KeyError: If required columns are missing.
        OSError: If output_path cannot be created or accessed.
        ValueError: If diagnoses DataFrame is empty.

    Reviewer:
        Samer A. Mohamed.
    """
    
    # Validate input data
    if diagnoses.empty:
        raise ValueError("break_up_diagnoses_by_subject(): Diagnoses DataFrame is empty - no data to partition")
    
    required_columns = ['subject_id', 'stay_id', 'seq_num']
    missing_columns = [col for col in required_columns if col not in diagnoses.columns]
    if missing_columns:
        raise KeyError(f"break_up_diagnoses_by_subject(): Missing required columns in diagnoses: {missing_columns}")
    
    # Create output directory if it doesn't exist
    try:
        os.makedirs(output_path, exist_ok=True)
    except OSError as e:
        raise OSError(f"break_up_diagnoses_by_subject(): Cannot create output directory {output_path}: {e}")
    
    # Determine which subjects to process
    subjects_to_process = diagnoses['subject_id'].unique() if subjects is None else subjects
    total_subjects = len(subjects_to_process)
    
    if total_subjects == 0:
        print("Warning from break_up_diagnoses_by_subject(): No subjects to process")
        return
    
    print(f"INFO: Partitioning diagnoses by subject:")
    print(f"  - Total subjects to process: {total_subjects}")
    print(f"  - Output directory: {output_path}")
    
    # Process each subject with progress bar and error handling
    for subject_id in tqdm(subjects_to_process, total=total_subjects,
                          desc='Partitioning diagnoses by subject'):
        try:
            # Create subject-specific directory (should already exist from stays partitioning)
            subject_dir = os.path.join(output_path, str(subject_id))
            os.makedirs(subject_dir, exist_ok=True)
            
            # Filter and sort diagnoses for current subject
            subject_diagnoses = diagnoses[diagnoses['subject_id'] == subject_id].copy()
            subject_diagnoses = subject_diagnoses.sort_values(by=['stay_id', 'seq_num'])  # Clinical order
            
            # Save to subject's diagnoses.csv file
            output_file = os.path.join(subject_dir, 'diagnoses.csv')
            subject_diagnoses.to_csv(output_file, index=False)
            
        except Exception as e:
            print(f"Warning from break_up_diagnoses_by_subject(): Failed to process subject {subject_id}: {e}")
            continue


def read_events_table_and_break_up_by_subject_using_item_id(table_path, output_path,
                                              items_to_keep=None, subjects_to_keep=None):
    """
    Process MIMIC-IV events table and organize data by subject into individual CSV files.
    
    This function reads a MIMIC-IV clinical events table (chartevents, labevents, or outputevents),
    filters data based on optional criteria, and creates separate CSV files for each patient
    containing all their clinical events in a standardized format.
    
    Args:
        table_path (str): Path to the table's directory ('chartevents', 'labevents', 'outputevents').
        output_path (str): Directory where subject data will be written.
        items_to_keep (list, optional): Specific item IDs to include. If None, all items are included.
        subjects_to_keep (list, optional): Specific subject IDs to include. If None, all subjects are included.
    
    Returns:
        None: Results are written to disk as CSV files organized by subject
    
    Example:
        >>> read_events_table_and_break_up_by_subject_using_item_id(
        ...     table_path='/data/mimic-iv/chartevents.csv',
        ...     output_path='/output/patient_data',
        ...     items_to_keep=[220045, 220210],
        ...     subjects_to_keep=[10001, 10002]
        ... )
    
    Reviewer:
        Samer A. Mohamed.
    """

    # Extract table name once at the start
    table_name = os.path.splitext(os.path.basename(table_path))[0]
    
    # Define the standardized output format for all event types
    OUTPUT_HEADER = ['subject_id', 'hadm_id', 'stay_id', 'charttime', 'itemid', 'value', 'valuenum']
    
    # Convert filter lists to sets for faster lookups
    if items_to_keep is not None:
        items_to_keep = set(str(item_id) for item_id in items_to_keep)
    
    if subjects_to_keep is not None:
        subjects_to_keep = set(str(subject_id) for subject_id in subjects_to_keep)
    
    # Internal class to track processing state for current subject
    class SubjectDataBuffer:
        """Buffer to accumulate events for the current subject being processed."""
        
        def __init__(self):
            self.current_subject_id = ''      # ID of subject currently being processed
            self.accumulated_events = []      # List of events accumulated for current subject
    
    
    def write_subject_events_to_file():
        """
        Write all accumulated events for current subject to their CSV file.
        
        Creates subject directory if needed and appends events to existing file
        or creates new file with header if it doesn't exist.
        """
        if not data_buffer.accumulated_events:
            return  # Nothing to write
        
        # Create subject-specific directory
        subject_dir = os.path.join(output_path, str(data_buffer.current_subject_id))
        os.makedirs(subject_dir, exist_ok=True)
        
        # Define subject events file path
        events_file_path = os.path.join(subject_dir, 'events.csv')
        
        # Write header if file doesn't exist, otherwise append
        file_mode = 'a'  # Append mode
        if not os.path.exists(events_file_path):
            file_mode = 'w'  # Write mode for new file
            with open(events_file_path, 'w') as f:
                f.write(','.join(OUTPUT_HEADER) + '\n')
        
        # Write accumulated events to file
        with open(events_file_path, 'a') as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_HEADER, quoting=csv.QUOTE_ALL)
            writer.writerows(data_buffer.accumulated_events)
        
        # Clear buffer after writing
        data_buffer.accumulated_events = []
    
    
    def process_event_row(row):
        """
        Process a single event row from the source table.
        
        Applies filters, transforms data format, and adds to current subject buffer.
        Handles subject transitions by writing buffer when subject changes.
        
        Args:
            row (dict): A single row from the events table
        """
        # Apply subject filter if specified
        if subjects_to_keep is not None and row['subject_id'] not in subjects_to_keep:
            return
        
        # Apply item filter if specified  
        if items_to_keep is not None and row['itemid'] not in items_to_keep:
            return
        
        # Transform row to standardized output format
        processed_event = {
            'subject_id': row['subject_id'],
            'hadm_id': row['hadm_id'],
            'stay_id': row.get('stay_id', ''),  # Handle missing stay_id gracefully
            'charttime': row['charttime'],
            'itemid': row['itemid'],
            'value': row['value'],
            # OUTPUTEVENTS table uses 'valueuom' instead of 'valuenum'
            'valuenum': row['valueuom'] if table_name.upper() == 'OUTPUTEVENTS' else row['valuenum']
        }
        
        # Check if we're starting a new subject
        current_row_subject = row['subject_id']
        if data_buffer.current_subject_id and data_buffer.current_subject_id != current_row_subject:
            write_subject_events_to_file()
        
        # Add event to buffer and update current subject
        data_buffer.accumulated_events.append(processed_event)
        data_buffer.current_subject_id = current_row_subject
    
    
    # Initialize data buffer for tracking current subject
    data_buffer = SubjectDataBuffer()
    
    # Get total rows for progress bar
    total_rows = estimate_row_count(table_path)
    
    # Process all rows in the events table
    for row, row_number, _ in tqdm(
        read_events_table_by_row(table_path),
        total=total_rows,
        desc=f'Processing {table_name} table'
    ):
        process_event_row(row)
    
    # Write any remaining events in buffer after processing all rows
    if data_buffer.current_subject_id:
        write_subject_events_to_file()
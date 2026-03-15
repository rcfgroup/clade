"""
Reviewed on Sun October 19 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

This code defines a number of methods used for subject-based processing.

The code is used as a utility for useful data/feature processing for machine learning.

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import numpy as np
import os
import pandas as pd
from pipeline.util import dataframe_from_csv


def read_stays(subject_path):
    """
    Reads and processes stays data for a single patient.
    
    Loads the stays.csv file for a specific subject, converts datetime columns to proper format,
    and sorts the stays chronologically by admission and discharge times.
    
    Args:
        subject_path (str): Path to the subject's directory containing stays.csv
        
    Returns:
        pandas.DataFrame: Processed stays data with:
            - intime: hospital/ICU admission datetime
            - outtime: hospital/ICU discharge datetime  
            - dod: Date of death datetime
            - deathtime: Hospital-recorded death datetime
            - Stays sorted chronologically by admission then discharge time
            
    Raises:
        FileNotFoundError: If stays.csv does not exist in subject_path
        ValueError: If datetime conversion fails
        
    Notes:
        - Stays are sorted to ensure temporal analysis can be performed correctly

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate file existence
    stays_file = os.path.join(subject_path, 'stays.csv')
    if not os.path.exists(stays_file):
        raise FileNotFoundError(f"Stays file not found: {stays_file}")
    
    # Load stays data from CSV file
    try:
        stays = dataframe_from_csv(stays_file, index_col=None)
    except Exception as e:
        raise ValueError(f"Failed to read stays CSV file: {e}")
    
    # Validate required columns exist
    if 'mimic' in subject_path.lower():
        required_columns = ['admittime', 'dischtime', 'intime', 'insurance', 'language', 'outtime', 'dod', 'deathtime', 'stay_id', 'age', 'mortality_inhospital', 'gender', 'race', 'prev_admit']
    elif 'capai' in subject_path.lower():
        required_columns = ['admittime', 'dischtime', 'hadm_id', 'deathtime', 'age', 'mortality_inhospital', 'mortality_post', 'gender', 'race', 'prev_admit', 'deterioration', 'arrest', 'init_ews', 'time_since_arrival_in_hosp_mins']
    missing_columns = [col for col in required_columns if col not in stays.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns in stays data: {missing_columns}")
    stays = stays.rename(columns={'mortality_inhospital': 'mortality'})
    
    # Convert datetime columns to proper pandas datetime format
    try:
        if 'intime' in stays.columns:
            stays.intime = pd.to_datetime(stays.intime)
        if 'outtime' in stays.columns:
            stays.outtime = pd.to_datetime(stays.outtime)
        stays.admittime = pd.to_datetime(stays.admittime)
        stays.dischtime = pd.to_datetime(stays.dischtime)
        if 'dod' in stays.columns:
            stays.dod = pd.to_datetime(stays.dod)
        stays.deathtime = pd.to_datetime(stays.deathtime)
    except Exception as e:
        raise ValueError(f"Failed to convert datetime columns: {e}")
    
    # Sort stays chronologically by admission time (primary) and discharge time (secondary)
    if 'intime' in stays.columns and 'outtime' in stays.columns:
        stays.sort_values(by=['intime', 'outtime'], inplace=True)
    else:
        stays.sort_values(by=['admittime', 'dischtime'], inplace=True)
    
    return stays


def read_diagnoses(subject_path):
    """
    Reads patient diagnosis data from the diagnoses.csv file.
    
    Loads the diagnosis records for a specific patient, containing ICD codes
    and clinical descriptions for conditions documented during hospitalization.
    
    Args:
        subject_path (str): Path to the subject's directory containing diagnoses.csv
        
    Returns:
        pandas.DataFrame: Diagnosis data with columns typically including:
            - subject_id: Patient identifier
            - hadm_id: Hospital admission identifier  
            - stay_id: ICU stay identifier
            - icd_code: International Classification of Diseases code
            - seq_num: Diagnosis sequence number (priority/order)
            - long_title: Full description of the diagnosis
            
    Raises:
        FileNotFoundError: If diagnoses.csv does not exist in subject_path
        ValueError: If the CSV file cannot be parsed or required columns are missing
        
    Notes:
        - Diagnosis data is used for phenotype labeling and comorbidity analysis
        - Each row represents a single diagnosis code assigned during the hospital stay

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate file existence
    diagnoses_file = os.path.join(subject_path, 'diagnoses.csv')
    if not os.path.exists(diagnoses_file):
        raise FileNotFoundError(f"Diagnoses file not found: {diagnoses_file}")
    
    # Load diagnosis data from CSV file
    try:
        diagnoses = dataframe_from_csv(diagnoses_file, index_col=None)
    except Exception as e:
        raise ValueError(f"Failed to read diagnoses CSV file: {e}")
    
    # Validate required columns exist
    required_columns = ['stay_id', 'icd_code']
    missing_columns = [col for col in required_columns if col not in diagnoses.columns]
    
    if missing_columns:
        raise ValueError(
            f"Diagnoses file missing required columns: {missing_columns}. "
            f"Available columns: {list(diagnoses.columns)}"
        )
    
    return diagnoses


def read_events(subject_path, remove_null=True):
    """
    Reads and preprocesses clinical events data for a single patient.
    
    Loads clinical measurements (vitals, labs, outputs) from events.csv, handles missing values,
    and converts data types for consistent analysis.
    
    Args:
        subject_path (str): Path to the subject's directory containing events.csv
        remove_null (bool): If True, removes events with null/missing values
        
    Returns:
        pandas.DataFrame: Processed clinical events with:
            - charttime: Measurement datetime (properly formatted)
            - hadm_id: Hospital admission ID (missing values as -1)
            - stay_id: ICU stay ID (missing values as -1) 
            - valuenum: Numerical value as string (missing values as empty string)
            - Null values optionally removed from value column
            
    Raises:
        FileNotFoundError: If events.csv does not exist in subject_path
        ValueError: If datetime conversion or data processing fails
        KeyError: If required columns are missing
        
    Notes:
        - Clinical events include vital signs, laboratory results, and output measurements
        - Missing hadm_id/stay_id values are set to -1 to maintain data integrity
        - The optional null removal helps focus analysis on valid measurements

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate file existence
    events_file = os.path.join(subject_path, 'events.csv')
    if not os.path.exists(events_file):
        raise FileNotFoundError(f"Events file not found: {events_file}")
    
    # Load events data from CSV file
    try:
        events = dataframe_from_csv(events_file, index_col=None)
    except Exception as e:
        raise ValueError(f"Failed to read events CSV file: {e}")
    
    # Validate required columns exist
    if 'mimic' in subject_path.lower():
        required_columns = ['charttime', 'hadm_id', 'stay_id', 'value', 'valuenum']
    elif 'capai' in subject_path.lower():
        required_columns = ['charttime', 'hadm_id']

    missing_columns = [col for col in required_columns if col not in events.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns in events data: {missing_columns}")
    
    # Remove rows with null values in value column if requested
    if remove_null and 'value' in events.columns:
        events = events[events.value.notnull()]
    
    # Convert and clean data types
    try:
        events.charttime = pd.to_datetime(events.charttime)
        events.hadm_id = events.hadm_id.fillna(value=-1).astype(int)
        if 'stay_id' in events.columns:
            events.stay_id = events.stay_id.fillna(value=-1).astype(int)
        if 'valuenum' in events.columns:
            events.valuenum = events.valuenum.fillna('').astype(str)
    except Exception as e:
        raise ValueError(f"Failed to process events data types: {e}")
    
    return events


def get_events_for_stay(events, stayid, intime=None, outtime=None):
    """
    Filters clinical events for a specific stay, optionally within a time window.
    
    Extracts all clinical measurements (vitals, labs, outputs) associated with a 
    particular stay, with optional temporal filtering to focus on specific periods
    of the stay such as the first 24 hours or pre-discharge period.
    
    Args:
        events (pandas.DataFrame): Clinical events data with stay ID and charttime columns
        stayid (int): Stay identifier to filter events
        intime (datetime, optional): Start of time window for filtering
        outtime (datetime, optional): End of time window for filtering
        
    Returns:
        pandas.DataFrame: Filtered events containing only measurements for the 
                         specified stay, with stay identifier column removed
        
    Raises:
        KeyError: If required columns are missing from events DataFrame
        ValueError: If intime/outtime are provided but invalid
        
    Notes:
        - The stay identifier column is removed since all returned events belong to the same stay
        - Time filtering is inclusive (events at intime/outtime boundaries are included)
        - If time bounds are provided, only events within the stay AND time window are returned

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input DataFrame structure
    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")
    
    if ('stay_id' not in events.columns and 'hadm_id' not in events.columns) or \
        'charttime' not in events.columns:
        raise KeyError(f"Missing required columns in events: stay identifier and/or charttime are missing")

    # The column header associated with the stay identifier (the first column that contains the substring 'id')
    events_stay_id = 'stay_id' if 'stay_id' in events.columns else 'hadm_id'
    
    # Validate time parameters if provided
    if (intime is not None and outtime is None) or (intime is None and outtime is not None):
        raise ValueError("Both intime and outtime must be provided together, or neither")
    
    if intime is not None and outtime is not None:
        if intime >= outtime:
            raise ValueError("intime must be before outtime")
    
    # Filter events for the specified ICU stay
    stay_mask = (events[events_stay_id] == stayid)
    
    # Apply time window filtering if provided
    if intime is not None and outtime is not None:
        time_mask = (events.charttime >= intime) & (events.charttime <= outtime)
        # Combine with AND to get events for this stay AND within time window
        filtered_events = events[stay_mask & time_mask]
    else:
        # Get all events for the stay without time filtering
        filtered_events = events[stay_mask]
    
    # Remove stay_id column since it's now redundant (all events are for same stay)
    if events_stay_id in filtered_events.columns:
        filtered_events = filtered_events.drop(events_stay_id, axis=1)
    
    return filtered_events


def add_hours_elapsed_to_events(events, reference_time, remove_charttime=True):
    """
    Converts event timestamps to hours elapsed since a reference time.
    
    Transforms absolute datetime values to relative hours from a reference point,
    typically used to normalize time for ICU stay analysis where time zero is
    admission time.
    
    Args:
        events (pandas.DataFrame): Clinical events data with charttime column
        reference_time (datetime): Reference point for time zero (e.g., ICU admission)
        remove_charttime (bool): If True, removes the original charttime column
        
    Returns:
        pandas.DataFrame: Events with added 'HOURS' column representing hours 
                         elapsed since reference time
        
    Raises:
        KeyError: If charttime column is missing
        TypeError: If reference_time is not datetime-like
        ValueError: If time calculation fails
        
    Notes:
        - Hours are calculated as floating-point values (e.g., 1.5 = 1 hour 30 minutes)
        - Useful for creating consistent time features across different ICU stays
        - Reference time is typically ICU admission time (intime)

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate inputs
    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")
    
    if 'charttime' not in events.columns:
        raise KeyError("events must contain 'charttime' column")
    
    if not pd.api.types.is_datetime64_any_dtype(events.charttime):
        raise ValueError("charttime must be datetime type")
    
    if not pd.api.types.is_datetime64_any_dtype(pd.Series([reference_time])):
        raise TypeError("reference_time must be datetime-like")
    
    # Create copy to avoid modifying original data
    events_with_hours = events.copy()
    
    try:
        # Calculate hours elapsed since reference time
        time_delta = events_with_hours.charttime - reference_time
        events_with_hours['Hours'] = time_delta.dt.total_seconds() / 3600.0  # More efficient than apply
    except Exception as e:
        raise ValueError(f"Failed to calculate hours elapsed: {e}")
    
    # Remove original timestamp if requested
    if remove_charttime and 'charttime' in events_with_hours.columns:
        events_with_hours = events_with_hours.drop('charttime', axis=1)
    
    return events_with_hours


def convert_events_to_timeseries(events, variable_column='variable', variables=None):
    """
    Transforms clinical events from long format to time-series matrix format.
    
    Converts individual clinical measurements into a structured time-series where
    each row represents a unique timestamp and each column represents a clinical
    variable. Handles duplicate measurements by keeping the most recent value
    and ensures all expected variables are present in the output.
    
    Args:
        events (pandas.DataFrame): Clinical events in long format with columns:
            - charttime: Measurement timestamp
            - stay_id: ICU stay identifier  
            - variable: Clinical variable name
            - value: Measurement value
        variable_column (str): Column name containing variable identifiers
        variables (list): Expected variable names to include in output
        
    Returns:
        pandas.DataFrame: Time-series matrix with:
            - charttime: Measurement timestamps (sorted)
            - stay_id: Associated ICU stay ID
            - Columns for each clinical variable with measurement values
            
    Raises:
        KeyError: If required columns are missing from events DataFrame
        ValueError: If data processing fails
        
    Notes:
        - Duplicate measurements at same timestamp for same variable are resolved
          by keeping the last value (most recent recording)
        - Missing variables are added as NaN columns to maintain consistent structure
        - Output is sorted chronologically for time-series analysis

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate input DataFrame
    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")
    
    required_columns = ['charttime', 'stay_id', variable_column, 'value']
    missing_columns = [col for col in required_columns if col not in events.columns]
    if missing_columns:
        raise KeyError(f"Missing required columns in events: {missing_columns}")
    
    # Use empty list if no variables specified
    if variables is None:
        variables = []
    
    try:
        # Extract unique timestamps with stay_id metadata
        # This preserves the relationship between time points and ICU stays
        metadata = (events[['charttime', 'stay_id']]
                   .sort_values(by=['charttime', 'stay_id'])
                   .drop_duplicates(keep='first')
                   .set_index('charttime'))
        
        # Prepare events for pivoting - handle duplicates by keeping most recent value
        timeseries_data = (events[['charttime', variable_column, 'value']]
                          .sort_values(by=['charttime', variable_column, 'value'])
                          .drop_duplicates(subset=['charttime', variable_column], keep='last'))
        
        # Pivot to wide format: rows=timestamps, columns=variables, values=measurements
        timeseries = (timeseries_data.pivot(index='charttime', columns=variable_column, values='value')
                      .merge(metadata, left_index=True, right_index=True, how='left')
                      .sort_index(axis=0)
                      .reset_index())
        
        # Ensure all expected variables are present as columns (fill missing with NaN)
        for variable in variables:
            if variable not in timeseries.columns:
                timeseries[variable] = np.nan
        
        return timeseries
        
    except Exception as e:
        raise ValueError(f"Failed to convert events to time-series format: {e}")


def get_first_valid_from_timeseries(timeseries, variable):
    """
    Extracts the first non-null measurement for a specific variable from time-series data.
    
    Scans the time-series chronologically to find the initial valid measurement
    of a clinical variable, typically used to establish baseline values at ICU
    admission or for feature extraction in episodic data.
    
    Args:
        timeseries (pandas.DataFrame): Time-series data with variables as columns
        variable (str): Name of the clinical variable to extract
        
    Returns:
        float or np.nan: First valid measurement value, or NaN if no valid measurement exists
        
    Raises:
        TypeError: If timeseries is not a DataFrame or variable is not a string
        
    Notes:
        - Returns the chronologically first non-null value (following time index order)
        - Useful for capturing admission weights, heights, or initial vital signs
        - Returns NaN if variable doesn't exist or has no valid measurements

    Reviewer:
        Samer A. Mohamed
    """
    
    # Validate inputs
    if not isinstance(timeseries, pd.DataFrame):
        raise TypeError("timeseries must be a pandas DataFrame")
    
    if not isinstance(variable, str):
        raise TypeError("variable must be a string")
    
    # Check if variable exists in timeseries
    if variable not in timeseries.columns:
        return np.nan
    
    # Find first non-null value
    valid_mask = timeseries[variable].notnull()
    
    if not valid_mask.any():
        return np.nan
    
    # Get first valid value
    first_valid_index = valid_mask.idxmax()  # More efficient than np.where
    first_valid_value = timeseries.loc[first_valid_index, variable]
    
    return first_valid_value
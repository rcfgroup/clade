"""
Reviewed on Fri October 10 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

This code defines utility functions for other banchmark creation scripts. 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import pandas as pd
import numpy as np
import platform
import pickle
import json
import os

def dataframe_from_csv(path, header=0, index_col=0):
    """
    CSV file read function: converts a raw csv file into a dataframe.

    Args:
        path (str): File path.
        header (int): Specifies which row to use as column names 
            (defaults to '0': use first row as header).
        index_col (int): Specifies which column to use as the row index labels 
            (defaults to '0': use first column as numerical labels)

    Returns:
        Dataframe with header and index labels (unless header and/or index_col
            are passed down as 'None').

    Raises:
        N/A.

    Reviewer:
        Samer A. Mohamed.
    """
    try:
        return pd.read_csv(path, header=header, index_col=index_col)
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found at: {path}")
    except pd.errors.EmptyDataError:
        raise ValueError(f"CSV file is empty: {path}")


def temporal_train_test_split(stays, val_size=0.16, test_size=0.2, date_col='admittime'):
    """
    Temporal split function: Returns patient IDs for train/validation/test splits.

    Args:
        stays (df): Stays data frame.
        val_size (float): Validation split size.
        test_size (float): Test split size.
        date_col (str): Date column.

    Returns:
        split_df (df): Dataframe containing boolean states for train/validation/test.

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """
    # Get unique patients with their last admission date
    split_df = stays.groupby('subject_id')[date_col].max().reset_index()
    
    # Sort by admission date (chronological order)
    split_df = split_df.sort_values(date_col)
    split_df['test_or_not'] = 0
    split_df['val_or_not'] = 0

    # Split patients temporally - use iloc for positional indexing
    test_split_idx = int(len(split_df) * (1 - test_size))
    val_split_idx = int(len(split_df) * (1 - (test_size + val_size)))
    split_df.iloc[test_split_idx:, split_df.columns.get_loc('test_or_not')] = 1
    split_df.iloc[val_split_idx:test_split_idx, split_df.columns.get_loc('val_or_not')] = 1
    
    return split_df[['subject_id', 'test_or_not', 'val_or_not']]


def calculate_mews_score(row):
    """
    Calculate original MEWS (1997) score without consciousness.
    
    Parameters:
    - row: DataFrame row with columns (case-sensitive):
        'Heart Rate', 'Oxygen saturation', 'Respiratory rate', 
        'Systolic blood pressure', 'Temperature'
    
    Returns:
    - mews_score: Total MEWS score (0-18)

    Developer:
        Samer A. Mohamed.
    
    Based on: Subbe CP, et al. "Validation of a modified Early Warning Score 
    in medical admissions." QJM 2001;94:521-526.
    """
    score = 0
    
    # 1. Respiratory Rate (breaths/min)
    rr = row['Respiratory rate']
    if pd.notna(rr):
        if rr <= 8:
            score += 3
        elif 9 <= rr <= 14:
            score += 1
        elif 15 <= rr <= 20:
            score += 0
        elif 21 <= rr <= 29:
            score += 2
        elif rr >= 30:
            score += 3
    
    # 2. Oxygen Saturation (%)
    spo2 = row['Oxygen saturation']
    if pd.notna(spo2):
        if spo2 < 85:
            score += 3
        elif 85 <= spo2 <= 89:
            score += 2
        elif 90 <= spo2 <= 94:
            score += 1
        elif spo2 >= 95:
            score += 0
    
    # 3. Temperature (°C)
    temp = row['Temperature']
    if pd.notna(temp):
        if temp < 35.0:
            score += 3
        elif 35.0 <= temp <= 35.9:
            score += 1
        elif 36.0 <= temp <= 37.9:
            score += 0
        elif 38.0 <= temp <= 38.5:
            score += 1
        elif temp >= 38.6:
            score += 2
    
    # 4. Systolic Blood Pressure (mmHg)
    sbp = row['Systolic blood pressure']
    if pd.notna(sbp):
        if sbp < 70:
            score += 3
        elif 70 <= sbp <= 79:
            score += 2
        elif 80 <= sbp <= 99:
            score += 1
        elif 100 <= sbp <= 199:
            score += 0
        elif sbp >= 200:
            score += 2
    
    # 5. Heart Rate (bpm)
    hr = row['Heart Rate']
    if pd.notna(hr):
        if hr < 40:
            score += 3
        elif 40 <= hr <= 50:
            score += 1
        elif 51 <= hr <= 100:
            score += 0
        elif 101 <= hr <= 110:
            score += 1
        elif 111 <= hr <= 129:
            score += 2
        elif hr >= 130:
            score += 3
    
    return score


def calculate_mews_for_dataframe(df, add_breakdown=False):
    """
    Calculate MEWS scores for entire DataFrame.
    
    Parameters:
    - df: DataFrame with required vital sign columns
    - add_breakdown: If True, returns DataFrame with component scores
    
    Returns:
    - If add_breakdown=False: Series of total MEWS scores
    - If add_breakdown=True: DataFrame with component and total scores

    Developer:
        Samer A. Mohamed.
    """
    # Verify required columns exist
    required_cols = ['Heart Rate', 'Oxygen saturation', 'Respiratory rate', 
                     'Systolic blood pressure', 'Temperature']
    
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if not add_breakdown:
        # Calculate total scores only
        return df.apply(calculate_mews_score, axis=1)
    else:
        # Calculate with breakdown
        results = pd.DataFrame(index=df.index)
        
        # Calculate component scores
        def get_component_scores(row):
            scores = {}
            
            # Respiratory Rate
            rr = row['Respiratory rate']
            if pd.isna(rr):
                scores['RR_score'] = 0
            elif rr <= 8:
                scores['RR_score'] = 3
            elif 9 <= rr <= 14:
                scores['RR_score'] = 1
            elif 15 <= rr <= 20:
                scores['RR_score'] = 0
            elif 21 <= rr <= 29:
                scores['RR_score'] = 2
            else:
                scores['RR_score'] = 3
            
            # Oxygen Saturation
            spo2 = row['Oxygen saturation']
            if pd.isna(spo2):
                scores['SpO2_score'] = 0
            elif spo2 < 85:
                scores['SpO2_score'] = 3
            elif 85 <= spo2 <= 89:
                scores['SpO2_score'] = 2
            elif 90 <= spo2 <= 94:
                scores['SpO2_score'] = 1
            else:
                scores['SpO2_score'] = 0
            
            # Temperature
            temp = row['Temperature']
            if pd.isna(temp):
                scores['Temp_score'] = 0
            elif temp < 35.0:
                scores['Temp_score'] = 3
            elif 35.0 <= temp <= 35.9:
                scores['Temp_score'] = 1
            elif 36.0 <= temp <= 37.9:
                scores['Temp_score'] = 0
            elif 38.0 <= temp <= 38.5:
                scores['Temp_score'] = 1
            else:
                scores['Temp_score'] = 2
            
            # Systolic BP
            sbp = row['Systolic blood pressure']
            if pd.isna(sbp):
                scores['SBP_score'] = 0
            elif sbp < 70:
                scores['SBP_score'] = 3
            elif 70 <= sbp <= 79:
                scores['SBP_score'] = 2
            elif 80 <= sbp <= 99:
                scores['SBP_score'] = 1
            elif 100 <= sbp <= 199:
                scores['SBP_score'] = 0
            else:
                scores['SBP_score'] = 2
            
            # Heart Rate
            hr = row['Heart Rate']
            if pd.isna(hr):
                scores['HR_score'] = 0
            elif hr < 40:
                scores['HR_score'] = 3
            elif 40 <= hr <= 50:
                scores['HR_score'] = 1
            elif 51 <= hr <= 100:
                scores['HR_score'] = 0
            elif 101 <= hr <= 110:
                scores['HR_score'] = 1
            elif 111 <= hr <= 129:
                scores['HR_score'] = 2
            else:
                scores['HR_score'] = 3
            
            # Total score
            scores['MEWS_total'] = sum(scores.values())
            
            # Risk category
            total = scores['MEWS_total']
            if total <= 2:
                scores['Risk_category'] = 'Low'
            elif 3 <= total <= 4:
                scores['Risk_category'] = 'Medium'
            else:  # >= 5
                scores['Risk_category'] = 'High'
            
            return pd.Series(scores)
        
        # Apply to each row
        component_df = df.apply(get_component_scores, axis=1)
        
        # Combine with original data
        result_df = pd.concat([df[required_cols], component_df], axis=1)
        
        return result_df
    

class ClinicalDataStandardizer:
    """
    This class implements discretization and normalization of dataset task files into CSVs with well-defined time samples.

    Developer:
        Samer A. Mohamed.
    """  
    def __init__(self, config_path, timestep=1.0, impute_strategy='previous',
                 start_time='zero'):
        """
        Class constructor: initializes class parameters.
        
        Args:
            config_path (str): Path to the configuration file.
            timestep (float): Time step in hours.
            impute_strategy (str): Missing value imputation strategy.
            start_time (str): Reference time.
            
        Returns:
            N/A.
                
        Raises:
            N/A.

        Reviewer:
            Samer A. Mohamed
        """
        # Load configuration from JSON file for medical variable definitions
        with open(config_path) as f:
            config = json.load(f)
            self._is_categorical_channel = config['is_categorical_channel']                                     # Flag indicating which variables are categorical vs continuous
            self._possible_values = config['possible_values']                                                   # Possible values for categorical variables (e.g., GCS: [3, 4, ..., 15])
            self._normal_values = config['normal_values']                                                       # Normal/default values for imputation (e.g., normal HR = 72)
            self._id_to_channel = config["id_to_channel"]                                                       # numerical ID to string channels

        # Discretization parameters
        self._timestep = timestep                                                                               # Time bin size in hours (e.g., 0.8 = 48 minutes)
        self._start_time = start_time                                                                           # Time reference: 'zero' or 'relative'
        self._impute_strategy = impute_strategy                                                                 # How to handle missing data: 'zero', 'normal_value', 'previous', 'next'

        # Initialize statistics counters for monitoring discretization quality
        self._total_cells_sum = 0                                                                               # Number of cells (after filling)
        self._empty_cells_sum = 0                                                                               # Number of empty cells (before filling)
        self._bin_measurements_sum = 0                                                                          # Cumulative repeated measurements 

    def get_cont_clinical_vars(self):
        """
        Returns a list of the names of continuous clinical variables.
        
        Args:
            N/A.  
        
        Returns:
            y (list): List of the names of continuous clinical variables
        """
        y = [key for key, value in self._is_categorical_channel.items() if value is False]

        return y 

    def get_categ_clinical_vars(self):
        """
        Returns a list of the names of categorical clinical variables.
        
        Args:
            N/A.  
        
        Returns:
            y (list): List of the names of categorical clinical variables
        """
        y = [key for key, value in self._is_categorical_channel.items() if value is True]

        return y

    def discretize(self, X, end=None):
        """
        Convert irregular time-series medical data into regular time bins.
        
        Args:
            X (pd.df): Dataframe containing time-series data [[time, val1, val2, ...], ...]
            end (float): Optional end time for binning, defaults to max observed time
        
        Returns:
            X (pd.df): Discretized output dataframe
        """

        # First header must be "Hours" (timestamps)
        assert X.columns[0] == "Hours"
        assert all(col in self._id_to_channel for col in X.columns[1:])                                         # Skip Hours

        # Find violations where timestamps don't increase
        eps = 1e-6
        if (np.diff(X["Hours"].astype(float).values) <= -eps).any():
            raise AssertionError(f"error from transform(): Timestamps must be strictly increasing.")

        # Determine time reference point for binning
        if self._start_time == 'relative':
            first_time = X["Hours"].astype(float).iloc[0]                                                       # Use first measurement as time zero
        elif self._start_time == 'zero':
            first_time = 0.0                                                                                    # Use absolute zero as reference
        else:
            raise ValueError("start_time is invalid")

        # Adjust time stamps through temporal approximations or binning 
        X['Hours'] = (X['Hours'].astype(float).values/self._timestep).astype(int) * self._timestep

        # Define aggregation: last non-null value for each column except 'Hours'
        def last_non_null(series):
            # Drop NaN values and get last if exists, else NaN
            non_null = series.dropna()
            self._bin_measurements_sum += len(non_null)
            return non_null.iloc[-1] if len(non_null) > 0 else np.nan

        # Apply aggregation
        X = X.groupby('Hours', as_index=False).agg({
            col: last_non_null for col in X.columns if col != 'Hours'
        })

        # Apply time limit
        if end is not None:
            X = X[X['Hours'] <= end-first_time]

        # Fill missing hours with nans
        start_hour = X['Hours'].iloc[0]
        end_hour = X['Hours'].iloc[-1]
        complete_hours = np.arange(start_hour, end_hour + 1e-9, self._timestep)
        X = X.set_index('Hours').reindex(complete_hours).reset_index()

        # Empty bins statistic
        feature_cols_only = X.drop(columns=['Hours'])
        self._empty_cells_sum += feature_cols_only.isna().sum().sum()                                           # Increment the number of empty cells
        self._total_cells_sum += feature_cols_only.size                                                         # Increment the total number of cells

        # Impute missing values
        if self._impute_strategy == 'previous':
            X = X.ffill()                                                                                       # Forward fill
            X = X.bfill()                                                                                       # Backward fill fallback
        elif self._impute_strategy == 'next':
            X = X.bfill()                                                                                       # Backward fill
            X = X.ffill()                                                                                       # Forward fill fallback
        elif self._impute_strategy == 'normal_value':
            for channel in X.columns[1:]:
                X[channel] = X[channel].fillna(self._normal_values[channel])                                    # Fill missing values
        elif self._impute_strategy == 'zero':
            X = X.fillna(0.0)                                                                                   # Fill with zeros    
        else:
            raise ValueError("error from transform(): Impute strategy is invalid")

        return X

    def print_statistics(self):
        """Print discretization quality statistics"""
        print("statistics of discretizer:")
        
        # Check if any data processed
        if self._total_cells_sum == 0:
            print("\tNo data processed yet")
            return
        
        # Empty cells percentage
        empty_percent = 100.0 * self._empty_cells_sum / self._total_cells_sum
        print(f"\tEmpty cells % after binning = {empty_percent:.2f}%")
        
        # Measurements per bin (avoid divide by zero)
        non_empty_cells = self._total_cells_sum - self._empty_cells_sum
        if non_empty_cells > 0:
            avg_measurements = self._bin_measurements_sum / non_empty_cells
            print(f"\taverage measurements per non-empty cell = {avg_measurements:.2f}")
        else:
            print(f"\taverage measurements per bin = N/A (no non-empty cells)")

def compute_consciousness_from_news2(df, ews_col='ews', oxygen_supplement_col='Oxygen supplement'):
    """
    Compute Consciousness (Alert = 1, Not Alert = 0) from NEWS2 components and total EWS.
    
    Args:
        df: DataFrame containing NEWS2 component columns and total EWS
        ews_col: Name of the total NEWS2 score column (default: 'ews')
        oxygen_supplement_col: Name of oxygen supplement column (0 = room air, 1 = on oxygen)
    
    Returns:
        Series with consciousness values (1 = Alert, 0 = Not Alert, NaN = cannot compute)
    """
    
    # Define scoring functions for each parameter
    def get_respiratory_score(rr):
        if pd.isna(rr):
            return np.nan
        if rr <= 8:
            return 3
        elif 9 <= rr <= 11:
            return 1
        elif 12 <= rr <= 20:
            return 0
        elif 21 <= rr <= 24:
            return 2
        else:  # >=25
            return 3
    
    def get_oxygen_saturation_score(spo2):
        if pd.isna(spo2):
            return np.nan
        # Scale 1 (for most patients)
        if spo2 <= 91:
            return 3
        elif 92 <= spo2 <= 93:
            return 2
        elif 94 <= spo2 <= 95:
            return 1
        else:  # >=96
            return 0
    
    def get_systolic_bp_score(sbp):
        if pd.isna(sbp):
            return np.nan
        if sbp <= 90:
            return 3
        elif 91 <= sbp <= 100:
            return 2
        elif 101 <= sbp <= 110:
            return 1
        elif 111 <= sbp <= 219:
            return 0
        else:  # >=220
            return 2
    
    def get_pulse_score(hr):
        if pd.isna(hr):
            return np.nan
        if hr <= 40:
            return 3
        elif 41 <= hr <= 50:
            return 1
        elif 51 <= hr <= 90:
            return 0
        elif 91 <= hr <= 110:
            return 1
        elif 111 <= hr <= 130:
            return 2
        else:  # >=131
            return 3
    
    def get_temperature_score(temp):
        if pd.isna(temp):
            return np.nan
        if temp <= 35.0:
            return 3
        elif 35.1 <= temp <= 36.0:
            return 1
        elif 36.1 <= temp <= 38.0:
            return 0
        elif 38.1 <= temp <= 39.0:
            return 1
        else:  # >=39.1
            return 2
    
    def get_oxygen_supplement_score(oxy):
        if pd.isna(oxy):
            return np.nan
        return 2 if oxy == 1 else 0
    
    # Calculate component scores
    df = df.copy()
    
    # Assume column names match your data
    # Adjust these column names to match your actual column names
    resp_score = df['Respiratory rate'].apply(get_respiratory_score)
    spo2_score = df['Oxygen saturation'].apply(get_oxygen_saturation_score)
    sbp_score = df['Systolic blood pressure'].apply(get_systolic_bp_score)
    pulse_score = df['Heart Rate'].apply(get_pulse_score)
    temp_score = df['Temperature'].apply(get_temperature_score)
    oxygen_score = df[oxygen_supplement_col].apply(get_oxygen_supplement_score)
    
    # Sum the component scores (excluding consciousness)
    component_sum = (resp_score + spo2_score + sbp_score + 
                     pulse_score + temp_score + oxygen_score)
    
    # Get total EWS
    total_ews = df[ews_col]
    
    # Solve for consciousness score
    consciousness_score = total_ews - component_sum
    
    # Convert to binary: 1 = Alert (score 0), 0 = Not Alert (score 3)
    # Only assign where consciousness_score is 0 or 3 and no NaN in components
    valid_mask = consciousness_score.isin([0, 3]) & component_sum.notna() & total_ews.notna()
    
    consciousness = pd.Series(np.nan, index=df.index)
    consciousness.loc[valid_mask & (consciousness_score == 0)] = 1  # Alert
    consciousness.loc[valid_mask & (consciousness_score == 3)] = 0  # Not Alert
    
    # Optional: Warn about invalid calculations
    invalid = ~valid_mask & component_sum.notna() & total_ews.notna()
    
    return consciousness
"""
Reviewed on Mon December 1 2025

Code sourced from: https://github.com/nyuad-cai/MedFuse/tree/main

Description:

This code defines utility functions for task dataset files (discretization of time samples and normalization of features). 

The original code was written in Python 2 and adapted by the reviewer into Python 3.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import numpy as np
import platform
import pickle
import json
import os


class Discretizer:
    """
    This class implements discretization of dataset task files into CSVs with well-defined time samples.

    Developer:
        Samer A. Mohamed.
    """  
    def __init__(self, timestep=2.0, impute_strategy='previous', start_time='zero',
                 config_path= 'ehr_utils/resources/discretizer_config.json'):
        """
        Class constructor: initializes class parameters.
        
        Args:
            timestep (float): Time step in hours.
            impute_strategy (str): Missing value imputation strategy.
            start_time (str): Reference time.
            config_path (str): Path to the configuration file.
            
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

        # Discretization parameters
        self._timestep = timestep                                                                               # Time bin size in hours (e.g., 0.8 = 48 minutes)
        self._start_time = start_time                                                                           # Time reference: 'zero' or 'relative'
        self._impute_strategy = impute_strategy                                                                 # How to handle missing data: 'zero', 'normal_value', 'previous', 'next'

        # Initialize statistics counters for monitoring discretization quality
        self._total_cells_sum = 0                                                                               # Number of cells (after filling)
        self._empty_cells_sum = 0                                                                               # Number of empty cells (before filling)
        self._bin_measurements_sum = 0                                                                          # Cumulative repeated measurements 

    def transform(self, X, end=None):
        """
        Convert irregular time-series medical data into regular time bins.
        
        Args:
            X (pd.df): Dataframe containing time-series data [[time, val1, val2, ...], ...]
            end (float): Optional end time for binning, defaults to max observed time
        
        Returns:
            X_encoded (pd.df): Discretized output dataframe
        """

        # First header must be "Hours" (timestamps)
        assert X.columns[0] == "Hours"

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

        # Empty bins statistic
        self._empty_cells_sum += X.isna().sum().sum()                                                           # Increment the number of empty cells
        self._total_cells_sum += X.size                                                                         # Increment the total number of cells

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

        # One-hot encoding for categorical variables
        categorical_headers = []                                                                                # Identify which headers are categorical
        for header in X.columns:
            if header in self._is_categorical_channel:
                if self._is_categorical_channel[header]:
                    categorical_headers.append(header)
        X_encoded = pd.get_dummies(X, columns=categorical_headers, dtype=int)

        return X_encoded

    def print_statistics(self):
        """Print discretization quality statistics"""
        print("statistics of discretizer:")
        print(f"\taverage empty cells after binning = {100.0 * self._empty_cells_sum / self._total_cells_sum:.2f} percent")
        print(f"\taverage measurments per bin = {self._bin_measurements_sum / (self._total_cells_sum-self._empty_cells_sum):.2f} percent")



class Normalizer:
    """
    A class to normalize numerical data using z-score normalization (mean=0, std=1).
    
    This class can:
    1. Learn normalization parameters (mean, std) from training data
    2. Save/load learned parameters
    3. Apply normalization to new data using learned parameters
    
    Normalization formula: z = (x - mean) / std
    """
    
    def __init__(self, fields=None):
        """
        Initialize the Normalizer.
        
        Args:
            fields (list, optional): List of column indices to normalize.
                                     If None, normalize all columns.
        """
        # Learned normalization parameters (will be set after training)
        self._means = None    # Mean for each column
        self._stds = None     # Standard deviation for each column
        
        # Which columns to normalize (None = all columns)
        self._fields = None
        if fields is not None:
            # Convert to list and ensure proper type
            self._fields = [int(col) for col in fields]
        
        # Accumulators for online mean/std calculation
        self._sum_x = None    # Running sum of values for each column
        self._sum_sq_x = None # Running sum of squared values for each column
        self._count = 0       # Total number of samples seen
        
    def _feed_data(self, x):
        """
        Feed data to accumulate statistics for mean/std calculation.
        
        This method uses Welford's online algorithm to accumulate
        sum(x) and sum(x²) without storing all data in memory.
        
        Args:
            x (numpy.ndarray): 2D array of shape (n_samples, n_features)
        """
        # Ensure input is numpy array
        x = np.array(x, dtype=np.float64)
        
        # Update sample count
        self._count += x.shape[0]
        
        # Initialize accumulators if this is the first batch
        if self._sum_x is None:
            self._sum_x = np.sum(x, axis=0)           # Sum of values
            self._sum_sq_x = np.sum(x**2, axis=0)     # Sum of squared values
        else:
            # Accumulate statistics from new batch
            self._sum_x += np.sum(x, axis=0)
            self._sum_sq_x += np.sum(x**2, axis=0)
    
    def _save_params(self, save_file_path):
        """
        Calculate final mean/std from accumulated statistics and save to file.
        
        Uses the formula:
        mean = sum(x) / N
        std = sqrt(1/(N-1) * [sum(x²) - 2*mean*sum(x) + N*mean²])
        
        Args:
            save_file_path (str): Path where to save normalization parameters
        """
        # Small epsilon to avoid division by zero
        eps = 1e-7
        
        # Calculate mean and standard deviation
        N = self._count  # Total number of samples
        
        # Mean = sum(x) / N
        self._means = self._sum_x / N
        
        # Standard deviation using computational formula:
        # std² = 1/(N-1) * [sum(x²) - 2*mean*sum(x) + N*mean²]
        variance = (self._sum_sq_x - 2.0 * self._means * self._sum_x + N * self._means**2) / (N - 1)
        self._stds = np.sqrt(variance)
        
        # Ensure std is never zero (to avoid division by zero)
        self._stds[self._stds < eps] = eps
        
        # Save parameters to file
        with open(save_file_path, "wb") as save_file:
            pickle.dump(
                obj={'means': self._means, 'stds': self._stds},
                file=save_file,
                protocol=pickle.HIGHEST_PROTOCOL  # Use highest protocol for efficiency
            )
    
    def load_params(self, load_file_path):
        """
        Load pre-computed normalization parameters from file.
        
        Args:
            load_file_path (str): Path to saved normalization parameters
        
        Raises:
            FileNotFoundError: If the file doesn't exist
            pickle.UnpicklingError: If the file is corrupted
        """
        with open(load_file_path, "rb") as load_file:
            # Python 2/3 compatibility for pickle loading
            # Python 2 pickles need special encoding
            if platform.python_version().startswith('2'):
                dct = pickle.load(load_file)
            else:
                # Python 3: specify encoding for Python 2 compatibility
                dct = pickle.load(load_file, encoding='latin1')
            
            # Load learned parameters
            self._means = dct['means']
            self._stds = dct['stds']
    
    def transform(self, X):
        """
        Apply z-score normalization to data using learned parameters.
        
        Args:
            X (numpy.ndarray): 2D array of shape (n_samples, n_features)
        
        Returns:
            numpy.ndarray: Normalized data with same shape as input
        
        Raises:
            ValueError: If normalization parameters haven't been loaded/learned
        """
        # Check if parameters are loaded
        if self._means is None or self._stds is None:
            raise ValueError(
                "Normalization parameters not loaded. "
                "Call load_params() or train with _feed_data() and _save_params() first."
            )
        
        # Determine which columns to normalize
        if self._fields is None:
            # Normalize all columns
            fields = range(X.shape[1])
        else:
            # Normalize only specified columns
            fields = self._fields
        
        # Create a copy to avoid modifying the original data
        ret = X.astype(np.float64, copy=True)
        
        # Apply z-score normalization: (x - mean) / std
        for col in fields:
            ret[:, col] = (X[:, col] - self._means[col]) / self._stds[col]
        
        return ret
    
    def fit_transform(self, X, save_path=None):
        """
        Convenience method: learn parameters from data and transform it.
        
        Args:
            X (numpy.ndarray): Training data to learn normalization from
            save_path (str, optional): If provided, save learned parameters
        
        Returns:
            numpy.ndarray: Normalized training data
        """
        # Learn parameters from data
        self._feed_data(X)
        
        # Calculate and store parameters
        if save_path:
            self._save_params(save_path)
        else:
            # Calculate parameters without saving
            eps = 1e-7
            N = self._count
            self._means = self._sum_x / N
            variance = (self._sum_sq_x - 2.0 * self._means * self._sum_x + N * self._means**2) / (N - 1)
            self._stds = np.sqrt(variance)
            self._stds[self._stds < eps] = eps
        
        # Apply normalization to the same data
        return self.transform(X)


class Normalizer:
    def __init__(self, fields=None):
        self._means = None
        self._stds = None
        self._fields = None
        if fields is not None:
            self._fields = [col for col in fields]

        self._sum_x = None
        self._sum_sq_x = None
        self._count = 0

    def _feed_data(self, x):
        x = np.array(x)
        self._count += x.shape[0]
        if self._sum_x is None:
            self._sum_x = np.sum(x, axis=0)
            self._sum_sq_x = np.sum(x**2, axis=0)
        else:
            self._sum_x += np.sum(x, axis=0)
            self._sum_sq_x += np.sum(x**2, axis=0)

    def _save_params(self, save_file_path):
        eps = 1e-7
        with open(save_file_path, "wb") as save_file:
            N = self._count
            self._means = 1.0 / N * self._sum_x
            self._stds = np.sqrt(1.0/(N - 1) * (self._sum_sq_x - 2.0 * self._sum_x * self._means + N * self._means**2))
            self._stds[self._stds < eps] = eps
            pickle.dump(obj={'means': self._means,
                             'stds': self._stds},
                        file=save_file,
                        protocol=2)

    def load_params(self, load_file_path):
        with open(load_file_path, "rb") as load_file:
            if platform.python_version()[0] == '2':
                dct = pickle.load(load_file)
            else:
                dct = pickle.load(load_file, encoding='latin1')
            self._means = dct['means']
            self._stds = dct['stds']

    def transform(self, X):
        if self._fields is None:
            fields = range(X.shape[1])
        else:
            fields = self._fields
        ret = 1.0 * X
        for col in fields:
            ret[:, col] = (X[:, col] - self._means[col]) / self._stds[col]
        return ret

"""
Reviewed on Fri October 10 2025

Description:

This code defines utility functions for other banchmark creation scripts. 
The original code was written in Python 2 and adapted by the reviewer 
into Python 3.

@supervisor: Rob Free
@reviewer: Samer Ahmed
@affiliation: Univesity of Leicester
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
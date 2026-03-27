"""
Developed on Wed December 24 2025

Description:

This code defines pipeline utilities for SLAIDER's main and benchmarking models.

@developer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
import json
from tqdm import tqdm


# ==================== POSTPROCESSING ====================

def extract_split_data(original_dict, split):
    """
    Extract data for a specific split from a nested dictionary.
    
    Args:
        original_dict: Dictionary with 'train'/'test' as keys at various levels
        split: 'train' or 'test' - which split to extract
    
    Returns:
        New dictionary where any dictionary containing 'train' and 'test' keys
        is replaced by the value under the requested split

    Developer:
        Samer A. Mohamed
    """

    # Otherwise, process each key recursively
    result = {}
    for key, value in original_dict.items():
        if key == 'train' or key == 'test':
            result = original_dict[split]
        else:
            result[key] = extract_split_data(value, split)
    
    return result


def postprocess_to_torch_format(dataset, task_csv_dir, save_post_dir, post_mortality):
    """
    Convert all CSV files to PyTorch tensors for training/internal evaluation.
    
    Args:
        dataset (str): {'MIMIC4', 'CAPAI', etc.}
        task_csv_dir (str): Directory from which to retrieve task preprocessed csv files.
        save_post_dir (str): Directory to which post-processed tensors are saved.
        post_mortality (str): Whether to consider 30 days post-discharge period or not.

    Returns:
        N/A.

    Developer:
        Samer A. Mohamed.
    """

    # Access split list files
    dataset_data = {
        'train': 
        {
            'features': 
            {},
            'labels': 
            {
                'y_m': [], # Mortality label
                'y_d': [], # Deterioration label
                'y_los': [], # Length-of-stay label
                'arrest': [] # Arrest label
            },
            'stats':
            {}
        }, 
        'val': 
        {
            'features':
            {},
            'labels': 
            {
                'y_m': [],
                'y_d': [],
                'y_los': [],
                'arrest': []
            }
        }, 
        'test': 
        {
            'features': 
            {},
            'labels': 
            {
                'y_m': [],
                'y_d': [],
                'y_los': [],
                'arrest': []
            },
            'stats':
            {}
        }
    }
    splits = list(dataset_data.keys())

    # Import dataset statistics into training and test sets
    print(f'LOG: importing dataset statistics...')
    stats_path = os.path.join(task_csv_dir, dataset, 'stats.json')
    try:
        # Read the statistics file
        with open(stats_path, 'r') as f:
            stats = json.load(f)

        # Start filling split statistics
        for split in ['train', 'test']:
            # Import split statistics
            dataset_data[split]['stats'] = extract_split_data(stats, split)

            # Adjust mortality statistics
            if post_mortality == 'y':
                dataset_data[split]['stats']['outcome']['mortality'] = dataset_data[split]['stats']['outcome'].pop('mortality_post')
            else:
                del dataset_data[split]['stats']['outcome']['mortality_post']
    except FileNotFoundError:
        print(f"File not found: {stats_path}")

    # Processing csv files
    print(f'LOG: processing raw training task dataset files into usable torch files...')
    for split in splits:
        # Get unique episodes within the list file
        print(f'LOG: Handling {split} split...')
        list_file = pd.read_csv(os.path.join(task_csv_dir, dataset, split + '_listfile.csv'))                       # Read the split's list file
        list_file.columns = list_file.columns.str.lower()                                                           # Confirm list file columns are lowercase
        unique_episodes = list_file['episode_file'].unique()                                                        # Unique episodes/stays within file

        # Adjust mortality definition
        if post_mortality == 'y':
            list_file = list_file.drop('y_m', axis=1)
            list_file.rename(columns={'y_m_p': 'y_m'}, inplace=True)
            mortality_meta = 'Binary classification: patient 30-day postdischarge mortality (0=survived, 1=died)'
        else:
            list_file = list_file.drop('y_m_p', axis=1)
            mortality_meta = 'Binary classification: patient in-hospital mortality (0=survived, 1=died)'

        # Loop over episodes
        order_count = 0                                                                                             # Episode order within split
        for episode in tqdm(unique_episodes, desc="Processing episodes"):
            # Vital signs/dynamic features
            if split == 'train' or split == 'val':
                dynamic_features_df = pd.read_csv(os.path.join(task_csv_dir, dataset, 'train', episode))            # Read episode vital signs raw file
            else:
                dynamic_features_df = pd.read_csv(os.path.join(task_csv_dir, dataset, 'test', episode))             # Read episode vital signs raw file   
            
            # Run only once, since this repeats for each episode
            if split == splits[0] and episode == unique_episodes[0]:
                # Episode order within split (initialized as empty)
                dataset_data['train']['episode_order'] = []
                dataset_data['val']['episode_order'] = []
                dataset_data['test']['episode_order'] = []
                dataset_data['train']['episode_id'] = []
                dataset_data['val']['episode_id'] = []
                dataset_data['test']['episode_id'] = [] 
                dataset_data['train']['sub_id'] = []
                dataset_data['val']['sub_id'] = []
                dataset_data['test']['sub_id'] = []      

                # Labels
                label_cols = ['y_m', 'y_d', 'y_los', 'arrest']                                                      # Include desired tasks/labels that are recognized by the csv file       

                # Demographic/static features
                static_feature_cols = [feat for feat in list_file.columns if feat not in ['episode_file', 
                    'timer', 'stay_id', 'hadm_id', 'sub_id'] + label_cols]                                          # Include static features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable static features: {static_feature_cols}')

                # Construct static data dictionary
                dataset_data['train']['features']['static'] = {key: [] for key in static_feature_cols}
                dataset_data['val']['features']['static'] = {key: [] for key in static_feature_cols}
                dataset_data['test']['features']['static'] = {key: [] for key in static_feature_cols}

                # Vital signs
                dynamic_feature_cols = [col for col in dynamic_features_df.columns 
                        if col != 'Hours']                                                                          # Include desired features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable vital signs: {dynamic_feature_cols}')

                # Construct dynamic data dictionary
                dataset_data['train']['features']['dynamic'] = {key: [] for key in dynamic_feature_cols}
                dataset_data['val']['features']['dynamic'] = {key: [] for key in dynamic_feature_cols}
                dataset_data['test']['features']['dynamic'] = {key: [] for key in dynamic_feature_cols}

                # Read dynamic feature characteristics
                with open(os.path.join(task_csv_dir, dataset, 'channel_info.json'), 'r') as f:
                    channel_info = json.load(f)

                # Initialize metadata with feature information
                dataset_data['train']['metadata'] = {
                    'dataset_name': dataset,
                    'post_mortality': post_mortality,
                    'creation_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'static_features': {
                        'names': static_feature_cols,
                        'count': len(static_feature_cols),
                        'description': 'Patient demographic/static variables (one per episode)'
                    },
                    'dynamic_features': {
                        'names': dynamic_feature_cols,
                        'count': len(dynamic_feature_cols),
                        'description': 'Vital signs/time-varying measurements (per timepoint)',
                        'info': channel_info
                    },
                    'labels': {
                        'names': ['mortality', 'deterioration', 'los', 'cardiac arrest'],
                        'original_columns': label_cols,
                        'count': len(label_cols),
                        'tasks': {
                            'mortality': mortality_meta,
                            'deterioration': 'Binary classification: patient deterioration (0=stable, 1=deteriorated)',
                            'los': 'Regression: length of stay in hours',
                            'cardiac arrest': 'Binary classification: patient cardiac arrest (0=no arrest, 1=arrest)'
                        },
                        'description': 'Labels are flattened 1D tensors (one value per timepoint)'
                    },
                    'data_structure': {
                        'features': {
                            'dynamic': 'Dictionary with feature names as keys, each value is a concatenated 1D tensor of shape (total_timepoints,)',
                            'static': 'Dictionary with feature names as keys, each value is a tensor of shape (n_episodes, 1)'
                        },
                        'labels': 'Dictionary of 1D tensors, total length = sum of all episode_lengths',
                        'metadata': 'This dictionary with dataset information'
                    },
                    'sample_time': float(list_file[list_file['episode_file'] == episode]['timer'].sort_values().diff()[0])
                }
                
                # Copy metadata to other splits
                dataset_data['val']['metadata'] = dataset_data['train']['metadata'].copy()
                dataset_data['test']['metadata'] = dataset_data['train']['metadata'].copy()

            # Check dynamic features are all available
            if dynamic_features_df.isna().any().any():
                print(f"Warning: Episode {episode} has NaN values, skipping...")
                continue 
            
            # Episode dataframes
            subject_id = int(list_file.loc[list_file['episode_file'] == episode, 'sub_id'].iloc[0])
            merged_static_label_df_episode = list_file[list_file['episode_file']==episode][['timer'] \
                + static_feature_cols + label_cols]

            # Merge dataframes to maintain order
            merged = pd.merge(dynamic_features_df.sort_values('Hours'), merged_static_label_df_episode, left_on='Hours', 
                right_on='timer', how='inner').reset_index(drop=True)

            # Relabeling to keep a realistic display of risks
            if (merged['y_m'].iloc[0] == 0) and (merged['init_ews'].iloc[0] >= 7):
                # High initial risk, then survival: consider mortality initially then recovery 
                stable = merged['ews'] < 7
                groups = (stable != stable.shift()).cumsum()                                                        # Time groups with homogeneous condition
                last_recovery = merged[(stable) & (groups == groups.iloc[-1])]                                      # Exract last recovery group only if it counts directly toward discharge
                stab_idx = None
                if not last_recovery.empty:
                    # Check if last recovery time group contains a 24h continuous period
                    cond = last_recovery['ews'] < 7
                    stable_24 = cond.rolling(24, min_periods=24).sum() == 24
                    if stable_24.any():
                        stab_idx = stable_24[stable_24].index[0]
                merged['y_m'] = 1                                                                                   # Initialise labels
                if stab_idx is not None:
                    # Switch labels after stabilisation
                    merged.loc[merged.index > stab_idx, 'y_m'] = 0
            if (merged['y_m'].iloc[0] == 0) and (merged['arrest'].iloc[0] == 1):
                # Cardiac arrest happened, then survival: consider deterioration initially then stability
                stable = merged['ews'] < 5
                groups = (stable != stable.shift()).cumsum()                                                        # Time groups with homogeneous condition
                last_recovery = merged[(stable) & (groups == groups.iloc[-1])]                                      # Exract last recovery group only if it counts directly toward discharge
                stab_idx = None
                if not last_recovery.empty:
                    # Check if last recovery time group contains a 24h continuous period
                    cond = last_recovery['ews'] < 5
                    stable_24 = cond.rolling(24, min_periods=24).sum() == 24
                    if stable_24.any():
                        stab_idx = stable_24[stable_24].index[0]
                merged['y_d'] = 1                                                                                   # Initialise labels
                if stab_idx is not None:
                    # Switch labels after stabilisation
                    merged.loc[merged.index > stab_idx, 'y_d'] = 0

            merged = merged.drop(columns=['Hours', 'timer'])

            # Add to dictionary
            for key in static_feature_cols:
                dataset_data[split]['features']['static'][key].append(torch.tensor(pd.to_numeric(merged[key].values[0], 
                    errors='coerce'),
                    dtype=torch.float32))                                                                           # Separate demographic variables for episode
            for key in label_cols:
                dataset_data[split]['labels'][key].append(merged[key].values)                                       # Separate labels for episode
            for key in dynamic_feature_cols:
                dataset_data[split]['features']['dynamic'][key].append(torch.tensor(merged[key].values,
                    dtype=torch.float32))                                                                           # Separate dynamic variables/vital signs for episode
            dataset_data[split]['episode_order'].extend([order_count] * len(merged))                                # Append episode order
            dataset_data[split]['episode_id'].extend([episode] * len(merged))                                       # Append episode id
            dataset_data[split]['sub_id'].extend([subject_id] * len(merged))                                        # Append subject id

            # Increment episode order
            order_count+=1

        # Convert episode_order to 1D tensor
        dataset_data[split]['episode_order'] = torch.tensor(dataset_data[split]['episode_order'], dtype=torch.int32)
        
        # Convert labels to 1D tensor
        for key in label_cols:
            dataset_data[split]['labels'][key] = torch.tensor(np.concatenate(dataset_data[split]['labels'][key]), dtype=torch.float32)

        # Convert totality of dynamic features to a concatenated 2D tensor (per time point)
        for key in dynamic_feature_cols:
            dataset_data[split]['features']['dynamic'][key] = torch.cat(dataset_data[split]['features']['dynamic'][key], dim=0)

        # Convert totality of static features to a concatenated 2D tensor (per episode)
        for key in static_feature_cols:
            dataset_data[split]['features']['static'][key] = torch.stack(dataset_data[split]['features']['static'][key], dim=0)

        # Complete dataset metadata information
        # Dynamic
        for feature, desc in dataset_data[split]['metadata']['dynamic_features']['info'].items():
            if not desc['is_categorical']:
                feat = dataset_data[split]['features']['dynamic'][feature]
                dataset_data[split]['metadata']['dynamic_features']['info'][feature]['mean'] = torch.mean(feat.float()).item()
                if feat.numel() > 1:
                    # Use unbiased estimator (ddof=1) for sample standard deviation
                    dataset_data[split]['metadata']['dynamic_features']['info'][feature]['sigma'] = torch.std(feat.float(), unbiased=True).item()
                else:
                    # For single element, standard deviation is 0
                    dataset_data[split]['metadata']['dynamic_features']['info'][feature]['sigma'] = 0.0
        # Static
        dataset_data[split]['metadata']['static_features']['info'] = {key: {} for key in dataset_data[split]['metadata']['static_features']['names']}
        for feature in dataset_data[split]['metadata']['static_features']['names']:
            if feature in dataset_data['train']['stats']['categorical static']:
                dataset_data[split]['metadata']['static_features']['info'][feature]['is_categorical'] = True
                dataset_data[split]['metadata']['static_features']['info'][feature]['categ_min'] = 0
                dataset_data[split]['metadata']['static_features']['info'][feature]['categ_max'] = len(dataset_data['train']['stats']['categorical static'][feature]['count'].keys())-1
            else:
                dataset_data[split]['metadata']['static_features']['info'][feature]['is_categorical'] = False
                feat = dataset_data[split]['features']['static'][feature]
                dataset_data[split]['metadata']['static_features']['info'][feature]['mean'] = torch.mean(feat.float()).item()
                if feat.numel() > 1:
                    # Use unbiased estimator (ddof=1) for sample standard deviation
                     dataset_data[split]['metadata']['static_features']['info'][feature]['sigma'] = torch.std(feat.float(), unbiased=True).item()
                else:
                    # For single element, standard deviation is 0
                     dataset_data[split]['metadata']['static_features']['info'][feature]['sigma'] = 0.0

        print(f'LOG: {split} split saved to: {os.path.join(save_post_dir, dataset, split + ".pt")}')
        torch.save(dataset_data[split], os.path.join(save_post_dir, dataset, split + ".pt"))


def one_hot_encode(feat, categ_min, categ_max):
    """
    Encode categorical features using one-hot encoding.
    
    Args:
        feat (torch.Tensor): 1D feature tensor containing integer categorical values in range [categ_min, categ_max].
        categ_min (int): Minimum categorical value (inclusive). Number of classes = categ_
        # Adjust mortality definitionmax - categ_min + 1.
        categ_max (int): Maximum categorical value (inclusive). Number of classes = categ_max - categ_min + 1.
    
    Returns:
        encoded_feat (torch.Tensor): One-hot encoded tensor of shape (len(feat), categ_max - categ_min + 1)
                                      with dtype float32.
    
    Raises:
        ValueError: If feat contains values outside [categ_min, categ_max].
        TypeError: If feat is not a torch.Tensor or not 1D.
    
    Developer:
        Samer A. Mohamed.
    """
    
    # Input validation
    if not isinstance(feat, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(feat).__name__}")
    
    if feat.dim() != 1:
        raise ValueError(f"Expected 1D tensor, got {feat.dim()}D")
    
    if categ_max < categ_min:
        raise ValueError(f"categ_max must be >= {categ_min}, got {categ_max}")

    if feat.numel() == 0:
        raise ValueError("Input tensor is empty")

    # Rounding to avoid numerical imprecision issues 
    feat = torch.round(feat)
    
    # Check if values are within range
    if feat.min() < categ_min or feat.max() > categ_max:
        raise ValueError(f"feat values must be in [{categ_min}, {categ_max}]. "
                         f"Got min={feat.min()}, max={feat.max()}")
    
    # Number of classes = categ_max - categ_min + 1
    num_classes = categ_max - categ_min + 1
    
    # This maps: categ_min → 0, categ_min+1 → 1, ..., categ_max → num_classes-1
    feat_shifted = feat - categ_min
    
    # Convert to long if needed
    if feat_shifted.dtype != torch.long:
        feat_shifted = feat_shifted.long()
    
    # Create one-hot encoding (now values are 0-indexed)
    encoded_feat = F.one_hot(feat_shifted, num_classes=num_classes)
    
    # Convert to float32
    encoded_feat = encoded_feat.float()
    
    return encoded_feat
    
def normalize(feat, mean=None, sigma=None):
    """
    Normalize continuous variables.
    
    Args:
        feat (torch.Tensor): 1D tensor representing feature vector.
        mean (float, optional): Mean of the feature. If None, computed from feat.
        sigma (float, optional): Standard deviation of the feature. If None, computed from feat.
    
    Returns:
        normalized_feat (torch.Tensor): Normalized feature tensor (z-score normalized).
        mean (float): Mean of the feature (either provided or computed).
        sigma (float): Standard deviation of the feature (either provided or computed).
    
    Raises:
        TypeError: If feat is not a torch.Tensor.
        ValueError: If feat is not 1D, or if sigma is 0, or if feat has no elements.
    
    Developer:
        Samer A. Mohamed.
    """
    
    # Input validation
    if not isinstance(feat, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(feat).__name__}")
    
    if feat.dim() != 1:
        raise ValueError(f"Expected 1D tensor, got {feat.dim()}D")
    
    if feat.numel() == 0:
        raise ValueError("Input tensor is empty")
    
    # Compute statistics if not provided
    if mean is None:
        mean = torch.mean(feat.float()).item()
    else:
        # Ensure mean is float
        mean = float(mean)
    
    if sigma is None:
        # Use unbiased estimator (ddof=1) for sample standard deviation
        if feat.numel() > 1:
            sigma = torch.std(feat.float(), unbiased=True).item()
        else:
            # For single element, standard deviation is 0
            sigma = 0.0
    else:
        sigma = float(sigma)
    
    # Check for zero standard deviation
    if sigma == 0:
        # If sigma is zero, all values are identical
        # Return zeros (or you could return original values)
        normalized_feat = torch.zeros_like(feat, dtype=torch.float32)
        print(f"Warning: Zero standard deviation detected. Returning zeros.")
    else:
        # Perform z-score normalization
        normalized_feat = (feat.float() - mean) / sigma
    
    return normalized_feat, mean, sigma

# ==================== EVALUATION ====================

from LSTM_scripts.model import LSTM


def load_model(task, checkpoint_path):
    """
    Load the saved pre-trained model.
    
    Args:
        task: (e.g., mortality, deterioration, etc.)
        checkpoint_path: Path to the .pth file
    
    Returns:
        model: Loaded model in eval mode
        metadata: Model metadata
        config: Model config

    Developer:
        Samer A. Mohamed
    """

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Get model metadata
    model_metadata = checkpoint['model_metadata']
    config = checkpoint['config']
    
    # Recreate model with same architecture as training
    if 'lstm' in checkpoint_path:
        model = LSTM(
            input_dim=model_metadata['input_dim'],
            hidden_dim=model_metadata['hidden_dim'],
            batch_first=model_metadata['batch_first'],
            num_classes=model_metadata['num_classes'],
            layers_num=model_metadata['layers_num'],
            dropout=model_metadata['dropout'],
            task=task
        )
    
    # Load the state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Set to evaluation mode
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Task: {config['task']}")
    
    return model, model_metadata, config

def keep_count_paths(data):
    """
    Recursively keep only paths that contain a 'count' key.
    Returns a new dictionary with the same nested structure for paths that have 'count'.

    Args:
        data (dict): Dictionary containing dataset statistics.
    
    Returns:
        result (dict): Reduced dictionary containing counts only.

    Developer:
        Samer A. Mohamed
    """
    if isinstance(data, dict):
        result = {}
        for key, value in data.items():
            # If this key is 'count', keep it (as is)
            if key == 'count':
                return {key: value}
            
            # Otherwise, recursively process the value
            processed = keep_count_paths(value)
            if processed is not None:
                result[key] = processed
        
        return result if result else None
    else:
        # Non-dict values without 'count' are discarded
        return None

def add_counts(original, reduced):
    """
    Recursively add count values from original dictionary to reduced dictionary.
    
    Args:
        original: Full original dictionary with count values
        reduced: Reduced dictionary with existing count values
    
    Returns:
        Dictionary with counts incremented by original values

    Developer:
        Samer A. Mohamed
    """
    if not isinstance(reduced, dict):
        return reduced
    
    result = {}
    
    for key, value in reduced.items():
        if key == 'count':
            # Add the count value from original
            orig_count = original.get(key, 0)
            if isinstance(value, dict) and isinstance(orig_count, dict):
                # Both are dictionaries - add recursively
                result[key] = add_counts(orig_count, value)
            elif isinstance(value, (int, float)) and isinstance(orig_count, (int, float)):
                # Both are numbers - add them
                result[key] = value + orig_count
            else:
                # Fallback: keep reduced value
                result[key] = value
        elif isinstance(value, dict):
            # Recursively process nested structures
            if key in original and isinstance(original[key], dict):
                result[key] = add_counts(original[key], value)
            else:
                result[key] = value
        else:
            result[key] = value
    
    return result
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
from sklearn.metrics import roc_curve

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

def find_optimal_tau(y_true, y_probs):
    """
    Compute optimal threshold (tau) using Youden Index.
    
    Args:
        y_true (np.array): ground truth labels (0/1)
        y_probs (np.array): predicted probabilities
    
    Returns:
        tau (float): optimal threshold
        youden_max (float): max Youden index
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    
    youden = tpr - fpr
    idx = np.argmax(youden)
    
    tau = thresholds[idx]
    return tau, youden[idx]

# ==================== EVALUATION ====================

from LSTM_scripts.model import LSTM, lstm_postprocess_features, LSTM_Dataset, lstm_collate
from torch.utils.data import Dataset, DataLoader 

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

def generate_predictions(cluster, model_name, model, model_metadata, config, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    Generate predictions for all samples in the cluster using a trained model.
    
    Args:
        cluster (dict): Dictionary containing features, episode_order, etc.
        model_name (str): Name of the model as a string
        model (nn.Module): Trained model
        model_metadata (dict): Model metadata containing feature descriptions and other info
        config (dict): Model configuration file
        device (str): Device to run inference on
    
    Returns:
        predictions (torch.Tensor): Model outputs (probabilities for classification, values for regression)
        features (torch.Tensor): Processed features from LSTM backbone

    Developer:
        Samer A. Mohamed
    """

    model.eval()
    model = model.to(device)
    
    # Get max sequence length from model metadata
    max_seq_length = model_metadata['max_seq_length']

    # Map task to label key
    if config['task'] == 'mortality':
        label_key = 'y_m'
    elif config['task'] == 'deterioration':
        label_key = 'y_d'
    elif config['task'] == 'los':
        label_key = 'y_los'
    else:
        raise ValueError(f"Unknown task: {config['task']}")
    
    # Prepare feature descriptions for postprocessing
    static_feat_desc = model_metadata['static_feat_description']
    dynamic_feat_desc = model_metadata['dynamic_feat_description']
    
    # Extract features from cluster
    static_features_dict = {}
    dynamic_features_dict = {}
    
    for feat_name in static_feat_desc.keys():
        static_features_dict[feat_name] = cluster['features']['static'][feat_name]
    
    for feat_name in dynamic_feat_desc.keys():
        dynamic_features_dict[feat_name] = cluster['features']['dynamic'][feat_name]
    
    # Create feature dictionaries in the same format as training data
    feature_dict = {
        'static': static_features_dict,
        'dynamic': dynamic_features_dict
    }
    
    # Postprocess features using the same function as training
    if 'lstm' in model_name:
        static_features = lstm_postprocess_features(
            feature_dict['static'], 
            static_feat_desc
        )  # [num_episodes, D_static]
        
        dynamic_features = lstm_postprocess_features(
            feature_dict['dynamic'], 
            dynamic_feat_desc
        )  # [num_samples, D_dynamic]

        # Get labels from cluster (store for later verification)
        original_labels = cluster['labels'][label_key]  # [num_samples]

        # Create LSTM_Dataset (reusing existing class!)
        inference_dataset = LSTM_Dataset(
            episode_order_per_sample=cluster['episode_order'],
            dynamic_feats_per_sample=dynamic_features,
            static_feats_per_stay=static_features,
            labels_per_sample=original_labels,  # Using actual labels from cluster
            max_seq_length=max_seq_length,
            mode='per_sample'
        )

        # Create DataLoader with existing collate function
        inference_loader = DataLoader(
            inference_dataset,
            batch_size=64,
            shuffle=False,  # CRITICAL: Must be False to preserve order
            collate_fn=lstm_collate,
            num_workers=4,
            pin_memory=True
        )
    
    # Run inference
    all_outputs = []
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch in inference_loader:
            sequences = batch['sequences'].to(device)
            lengths = batch['lengths']
            
            outputs, feats = model(sequences, lengths)
            
            all_outputs.append(outputs.cpu())
            all_features.append(feats.cpu())
            all_labels.append(batch['labels'])

    # Concatenate all batches
    predictions = torch.cat(all_outputs, dim=0).squeeze(1)  # [num_samples]
    features_out = torch.cat(all_features, dim=0)  # [num_samples, hidden_dim]
    dataset_labels = torch.cat(all_labels, dim=0)  # [num_samples]
    
    # Verify that dataset labels match original labels (sanity check)
    if not torch.allclose(dataset_labels, original_labels):
        print("Warning: Labels from dataset differ from original cluster labels")
    
    # For classification tasks, apply sigmoid to get probabilities
    if config['task'] != 'los':
        probabilities = torch.sigmoid(predictions)
        return probabilities, features_out
    
    # For regression (LOS), return raw predictions
    return predictions, features_out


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


def convert_to_serializable(obj):
    """
    # Optionally save results
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

# ================= DISCRIMINATION METRICS ====================

from math import factorial
from scipy import stats
from typing import Dict, Optional, Tuple
import warnings

def soft_threshold_decision(
    predictions: np.ndarray,
    is_deteriorated: bool,
    threshold: float = 0.5,
    min_correct_fraction: float = 0.8,
    curvature: float = 2.5,
) -> bool:
    """
    Decision with soft tolerance based on strength of correct predictions.
    
    Accepts if BOTH conditions hold:
        1. At least min_correct_fraction of predictions are on the correct side.
        2. The average margin of incorrect predictions is <= tolerance,
           where tolerance is determined by the strength of correct predictions
           via an exponential mapping.
    
    Args:
        predictions: Array of probabilities in [0, 1]
        is_deteriorated: True if ground truth outcome is positive
        threshold: Decision boundary (predictions >= threshold = "positive")
        min_correct_fraction: Minimum proportion of predictions on correct side
        curvature: Exponential steepness. Higher = more forgiving at high strength.
                   Range 1-5 works well. Default 2.5.
    
    Returns:
        bool: True if the ensemble passes the decision criteria

    Developer:
        Samer A. Mohamed
    """
    epsilon = 1e-8
    
    if len(predictions) == 0:
        raise ValueError("predictions array cannot be empty")
    
    if is_deteriorated:
        correct_mask = predictions >= threshold
        margin = predictions - threshold
    else:
        correct_mask = predictions < threshold
        margin = threshold - predictions
    
    correct_fraction = correct_mask.mean()
    
    # Condition 1: enough correct predictions
    if correct_fraction < min_correct_fraction:
        return False
    
    # Get margins of correct predictions and calculate strength
    correct_margins = margin[correct_mask]
    max_possible_margin = (1 - threshold) if is_deteriorated else threshold
    s = np.mean(correct_margins) / (max_possible_margin + epsilon)
    s = np.clip(s, 0.0, 1.0)
    
    # Perform nonlinear mapping to calculate tolerance for incorrect predictions
    # r = normalized tolerance in [0, 1]
    denom = 1 - np.exp(curvature)
    r = (1 - np.exp(curvature * s)) / (denom + epsilon)
    
    max_tolerance = threshold if is_deteriorated else (1 - threshold)
    tolerance = r * max_tolerance
    
    # Condition 2: incorrect predictions must be within tolerance
    incorrect_mask = ~correct_mask
    if np.sum(incorrect_mask) == 0:
        return True  # No incorrect predictions to reject
    
    incorrect_margins = -margin[incorrect_mask]  # Convert to positive distances
    mean_incorrect = np.mean(incorrect_margins)
    
    return mean_incorrect <= tolerance

def autocorrelation_lag1(predictions):
    """
    Calculate lag-1 autocorrelation.
    High values (close to 1) indicate smooth, predictable series.
    Low values (close to 0 or negative) indicate randomness/chaos.
    For constant series, returns 1.0 (perfect predictability).

    Args:
        predictions (np array): time series array

    Returns:
        autocorr (float): autocorrelation in range [-1, 1]. Returns 1.0 for
                         constant series or insufficient data.

    Developer:
        Samer A. Mohamed
    """
    if len(predictions) < 3:
        return 1.0
    
    # np.corrcoef centres internally, so mean-centring is redundant
    autocorr = np.corrcoef(predictions[:-1], predictions[1:])[0, 1]
    
    # For constant series, corrcoef returns NaN; constant is perfectly predictable
    if np.isnan(autocorr):
        return 1.0
    
    return autocorr

def has_excessive_directional_changes(predictions, 
                                       window_hours=24, 
                                       max_changes=3, 
                                       min_change_magnitude=0.3,
                                       sample_time_hours=1.0):
    """
    Sliding window detector for excessive directional changes in probability trajectories.
    
    Args:
        predictions: array of predicted probabilities (0-1)
        window_hours: number of hours per window (default 24)
        max_changes: maximum allowed directional changes per window (default 3)
        min_change_magnitude: minimum absolute difference to count as a change (default 0.3)
        sample_time_hours: time between samples (1 hour is the default)
    
    Returns:
        bool: True if ANY window exceeds max_changes, False otherwise
    
    Developer:
        Samer A. Mohamed
    """
    # Determine window size and time series size
    window_size = int(window_hours/sample_time_hours)
    n = len(predictions)
    if n < 3:
        return False
    
    # If series is shorter than window, use the whole series
    if n < window_size:
        windows = [predictions]
    else:
        # Create list of sliding windows
        windows = [predictions[i:i+window_size] for i in range(n - window_size + 1)]
    
    # Initialize maximum number of changes among all windows to zero
    max_changes_found = 0
    
    # Loop over windows
    for idx, window in enumerate(windows):
        diffs = np.diff(window)
        significant_mask = np.abs(diffs) >= min_change_magnitude # Locate significant differences
        
        if np.any(significant_mask):
            directions = np.where(diffs > 0, 1, -1) # 1 for positive changes and -1 for no change or -ve changes
            significant_directions = directions[significant_mask] # Directions of significant changes (e.g., 1: positive significant change)
            changes = np.sum(significant_directions[:-1] != significant_directions[1:])
        else:
            changes = 0
        
        if changes > max_changes_found:
            max_changes_found = changes
    
    return max_changes_found > max_changes

def chaos_detection(predictions,
                    window_hours=24, 
                    max_changes=3, 
                    min_change_magnitude=0.3,
                    sample_time_hours=1.0):
    """
    Quantifies the magnitude of clinical chaos in ensemble predictions.
    
    Uses autocorrelation lag and number of significant directional changes in predictions with a specific window.
    
    Args:
        predictions: time series array (values typically in [0,1])
        window_hours: number of hours per window (default 24)
        max_changes: maximum allowed directional changes per window (default 3)
        min_change_magnitude: minimum absolute difference to count as a change (default 0.3)
        sample_time_hours: time between samples (1 hour is the default)
    
    Returns:
        chaos_status (bool): False = non-chaotic (predictable), True = chaotic (random)
    
    Developer:
        Samer A. Mohamed
    """
    
    return (autocorrelation_lag1(predictions) < 0.3) or has_excessive_directional_changes(predictions, 
                    window_hours=window_hours, 
                    max_changes=max_changes, 
                    min_change_magnitude=min_change_magnitude,
                    sample_time_hours=sample_time_hours)

def sliding_risk_detector(predictions, bin_num, threshold=0.5):
    """
    Sliding a window to check sustained score above threshold.
    """
    n = len(predictions)
    
    if n < bin_num:
        return np.all(predictions >= threshold)
    
    # Create boolean mask of values above threshold
    above_threshold = (predictions >= threshold).astype(int)
    
    # Convolve with ones to count number of True values in each window
    # This is equivalent to a sliding sum
    conv = np.convolve(above_threshold, np.ones(bin_num, dtype=int), mode='valid')
    
    # If any window has all bin_num values True, conv will equal bin_num
    return np.any(conv == bin_num)

def rubin_combine(estimates, variances):
    """
    Implements Rubin's rules to combine metrics from samples with readmissions into a single
    reliable estimate.

    Args:
        estimates (np array): Samples' estimates
        variances (np array): Samples' variances

    Returns:
        mean and CI's

    Developer:
        Samer A. Mohamed
    """
    # Remove NaN entries (e.g., subsamples with no positive cases)
    valid_mask = ~(np.isnan(estimates) | np.isnan(variances))
    estimates = estimates[valid_mask]
    variances = variances[valid_mask]
    J = len(estimates)
    
    if J < 2:
        return np.nan, np.nan, np.nan, np.nan, 0
    
    s_bar = np.mean(estimates)
    W = np.mean(variances)
    B = np.var(estimates, ddof=1)
    
    V_total = W + (1 + 1/J) * B
    
    if B > 0:
        v = (J - 1) * (1 + W / ((1 + 1/J) * B))**2
    else:
        v = J - 1
    
    v = max(v, 0.1)  # Prevent degenerate cases
    t = stats.t.ppf(0.975, v)
    
    ci_lower = s_bar - t * np.sqrt(V_total)
    ci_upper = s_bar + t * np.sqrt(V_total)
    
    return s_bar, np.sqrt(V_total), ci_lower, ci_upper, v

def compute_discrimination_metrics_with_rubin(task_agg_pass, task_agg_labels, task_agg_chaos, patient_ids, 
    weights=None, n_subsamples=100):
    """
    Compute sensitivity, specificity, precision using Rubin's rules
    to account for within-patient correlation (multiple stays per patient)
    with IPW weighting for fairness across subgroups (if needed).

    Args:
        task_agg_pass (torch tensor): Aggregated stay predictions
        task_agg_labels (torch tensor): Aggregated stay labels
        task_agg_chaos (torch tensor): Aggregated chaos incidents (1: chaos, 0: non-chaotic)
        patient_ids (np array): ID numbers associated with patients
        weights (np array): Pre-computed IPW weights for each stay
        n_subsamples (int): The number of subsamples for the rubin analysis

    Returns:
        discrimination dictionary

    Developer:
        Samer A. Mohamed
    """
    # Convert to numpy
    if torch.is_tensor(task_agg_pass):
        task_agg_pass = task_agg_pass.numpy()
    if torch.is_tensor(task_agg_labels):
        task_agg_labels = task_agg_labels.numpy()
    if torch.is_tensor(task_agg_chaos):
        task_agg_chaos = task_agg_chaos.numpy()
    if torch.is_tensor(patient_ids):
        patient_ids = patient_ids.numpy()

    # Initialize weights if they aren't given
    if weights is None:
        weights = np.ones_like(task_agg_labels)

    if torch.is_tensor(weights):
        weights = weights.numpy()

    weight_mean = weights.mean()
    weights = weights / weight_mean
    
    unique_patients = np.unique(patient_ids)
    
    # Store estimates from each subsample
    sens_estimates = []
    spec_estimates = []
    rej_estimates = []
    prec_estimates = []
    sens_variances = []
    spec_variances = []
    rej_variances = []
    prec_variances = []

    # Precompute once: for each patient, get all their indices
    patient_to_indices = {p: np.where(patient_ids == p)[0] for p in unique_patients}
    
    for _ in range(n_subsamples):
        # Subsample: select one stay per patient (if patient has multiple stays)
        # Vectorized: collect one random index per patient
        selected = np.array([np.random.choice(patient_to_indices[p]) for p in unique_patients])
        
        subsample_pass = task_agg_pass[selected]
        subsample_labels = task_agg_labels[selected]
        subsample_chaos = task_agg_chaos[selected]
        subsample_weights = weights[selected]
        
        # Compute metrics for this subsample
        tp = ((subsample_pass == 1) & (subsample_labels == 1)).dot(subsample_weights)
        tn = ((subsample_pass == 1) & (subsample_labels == 0)).dot(subsample_weights)
        fp = ((subsample_chaos == 0) & (subsample_pass == 0) & (subsample_labels == 0)).dot(subsample_weights)
        
        pos_weighted = subsample_weights[subsample_labels == 1].sum()
        neg_weighted = subsample_weights[subsample_labels == 0].sum()
        
        sens = tp / pos_weighted if pos_weighted > 0 else np.nan
        spec = tn / neg_weighted if neg_weighted > 0 else np.nan
        rej = ((subsample_chaos == 1).dot(subsample_weights)) / (pos_weighted + neg_weighted) if (pos_weighted + neg_weighted) > 0 else np.nan
        prec = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        
        # Weighted variance for this subsample (using the formula: s_hat * (1 - s_hat) / N)
        sens_var = sens * (1 - sens) / pos_weighted if pos_weighted > 0 else np.nan
        spec_var = spec * (1 - spec) / neg_weighted if neg_weighted > 0 else np.nan
        rej_var = rej * (1 - rej) / (pos_weighted + neg_weighted) if (pos_weighted + neg_weighted) > 0 else np.nan
        prec_var = prec * (1 - prec) / (tp + fp) if (tp + fp) > 0 else np.nan
        
        sens_estimates.append(sens)
        spec_estimates.append(spec)
        rej_estimates.append(rej)
        prec_estimates.append(prec)
        sens_variances.append(sens_var)
        spec_variances.append(spec_var)
        rej_variances.append(rej_var)
        prec_variances.append(prec_var)
    
    return {
        'sensitivity': dict(zip(['estimate', 'standard_error', 'ci_lower', 'ci_upper', 'df'], 
                                rubin_combine(np.array(sens_estimates), np.array(sens_variances)))),
        'specificity': dict(zip(['estimate', 'standard_error', 'ci_lower', 'ci_upper', 'df'], 
                                rubin_combine(np.array(spec_estimates), np.array(spec_variances)))),
        'rejection_rate': dict(zip(['estimate', 'standard_error', 'ci_lower', 'ci_upper', 'df'], 
                                rubin_combine(np.array(rej_estimates), np.array(rej_variances)))),
        'precision': dict(zip(['estimate', 'standard_error', 'ci_lower', 'ci_upper', 'df'], 
                                rubin_combine(np.array(prec_estimates), np.array(prec_variances))))
    }

# ==================== CALIBRATION METRICS ====================

import torch
from sklearn.isotonic import IsotonicRegression
from scipy.stats import chi2
from scipy.special import expit  # sigmoid function
import warnings
from sklearn.calibration import calibration_curve
import statsmodels.api as sm
import matplotlib.pyplot as plt

def compute_calibration_metrics(predictions, labels, weights=None, n_bins=10, method='equal_width'):
    """
    Compute calibration metrics including ECE, MCE, weighted_rmse_calibration, and reliability curve data.
    
    Args:
        predictions (np.ndarray): Predicted probabilities (0-1)
        labels (np.ndarray): Binary ground truth (0/1)
        weights (np.ndarray): Optional IPW weights for each sample
        n_bins (int): Number of bins for calibration estimation
        method (str): 'equal_width' (probability bins) or 'equal_frequency' (sample count bins)
    
    Returns:
        dict: Calibration metrics and reliability curve data

    Developer:
        Samer A. Mohamed
    """
    # Convert to numpy arrays if needed
    if torch.is_tensor(predictions):
        predictions = predictions.numpy()
    if torch.is_tensor(labels):
        labels = labels.numpy()
    if weights is not None and torch.is_tensor(weights):
        weights = weights.numpy()

    # Default weights if not provided
    if weights is None:
        weights = np.ones_like(predictions)

    # Normalize weights (preserve effective sample size)
    weights = weights / weights.mean()
    
    # Create bins based on method
    if method == 'equal_frequency':
        # Adaptive binning: equal number of samples per bin
        bin_edges = np.percentile(predictions, np.linspace(0, 100, n_bins + 1))
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
    else:
        # Equal width bins in probability space
        bin_edges = np.linspace(0, 1, n_bins + 1)
    
    # Initialize arrays
    bin_indices = np.digitize(predictions, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)
    
    # Compute calibration per bin (weighted)
    bin_stats = []
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() == 0:
            bin_stats.append({
                'n_samples': 0,
                'total_weight': 0,
                'pred_mean': 0,
                'true_mean': 0,
                'lower': 0,
                'upper': 0
            })
            continue
        
        pred_bin = predictions[mask]
        label_bin = labels[mask]
        weight_bin = weights[mask]

        total_weight = weight_bin.sum()
        pred_mean = np.sum(weight_bin * pred_bin) / total_weight
        true_mean = np.sum(weight_bin * label_bin) / total_weight
        n_effective = total_weight  # Effective sample size after weighting
        
        # Binomial confidence interval (Wilson score) using effective sample size
        z = 1.96  # 95% confidence
        p_hat = true_mean
        if n_effective > 0:
            lower = (p_hat + z*z/(2*n_effective) - z * np.sqrt((p_hat*(1-p_hat) + z*z/(4*n_effective))/n_effective)) / (1 + z*z/n_effective)
            upper = (p_hat + z*z/(2*n_effective) + z * np.sqrt((p_hat*(1-p_hat) + z*z/(4*n_effective))/n_effective)) / (1 + z*z/n_effective)
        else:
            lower, upper = 0, 0
        
        bin_stats.append({
            'n_samples': mask.sum(),
            'total_weight': total_weight,
            'pred_mean': pred_mean,
            'true_mean': true_mean,
            'lower': lower,
            'upper': upper
        })
    
    # Compute calibration errors
    bin_pred_means = np.array([b['pred_mean'] for b in bin_stats])
    bin_true_means = np.array([b['true_mean'] for b in bin_stats])
    bin_weights = np.array([b['total_weight'] for b in bin_stats]) / weights.sum()
    
    # ECE: Expected Calibration Error (weighted average)
    non_empty_mask = np.array([b['total_weight'] > 0 for b in bin_stats])
    ece = np.sum(bin_weights[non_empty_mask] * np.abs(
        bin_pred_means[non_empty_mask] - bin_true_means[non_empty_mask]
    ))
    
    # MCE: Maximum Calibration Error (worst-case)
    if non_empty_mask.any():
        mce = np.max(np.abs(bin_pred_means[non_empty_mask] - bin_true_means[non_empty_mask]))
    else:
        mce = 0.0
    
    # Weighted RMSE of calibration error
    weighted_rmse = np.sqrt(np.sum(bin_weights * (bin_pred_means - bin_true_means)**2))
    
    # Weighted Brier Score
    brier = np.sum(weights * (predictions - labels)**2) / weights.sum()
    
    # Weighted calibration slope and intercept
    predictions_clipped = np.clip(predictions, 1e-10, 1 - 1e-10)
    logit_preds = np.log(predictions_clipped / (1 - predictions_clipped))
    
    # Weighted logistic regression
    X = sm.add_constant(logit_preds)
    model = sm.GLM(
        labels, X,
        family=sm.families.Binomial(),
        var_weights=weights
    ).fit(disp=0)
    
    calibration_slope = model.params[1]
    calibration_intercept = model.params[0]
    calibration_slope_pvalue = model.pvalues[1]
    calibration_intercept_pvalue = model.pvalues[0]
    
    # Weighted Hosmer-Lemeshow test
    n_groups = 10
    hl_order = np.argsort(predictions)
    labels_sorted = labels[hl_order]
    predictions_sorted = predictions[hl_order]
    weights_sorted = weights[hl_order]
    
    group_size = len(predictions) // n_groups
    observed = []
    expected = []
    group_pred_means = []
    group_total_weights = []
    
    for i in range(n_groups):
        start = i * group_size
        end = (i + 1) * group_size if i < n_groups - 1 else len(predictions)
        group_labels = labels_sorted[start:end]
        group_preds = predictions_sorted[start:end]
        group_weights = weights_sorted[start:end]
        
        total_weight = group_weights.sum()
        p_bar = np.sum(group_weights * group_preds) / total_weight
        
        observed.append(np.sum(group_weights * group_labels))
        expected.append(np.sum(group_weights * group_preds))
        group_pred_means.append(p_bar)
        group_total_weights.append(total_weight)
    
    observed = np.array(observed)
    expected = np.array(expected)
    group_pred_means = np.array(group_pred_means)
    group_total_weights = np.array(group_total_weights)

    denom = group_total_weights * group_pred_means * (1 - group_pred_means)
    valid = denom > 0
    hl_stat = np.sum((observed[valid] - expected[valid])**2 / denom[valid])
    hl_pvalue = 1 - chi2.cdf(hl_stat, n_groups - 2)
    
    # Weighted Spiegelhalter's z-test
    numerator = np.sum(weights * (predictions - labels) * (1 - 2 * predictions))
    denominator = np.sqrt(np.sum(weights * predictions * (1 - predictions) * (1 - 2 * predictions)**2))
    spiegelhalter_z = numerator / denominator
    spiegelhalter_pvalue = 2 * (1 - stats.norm.cdf(np.abs(spiegelhalter_z)))
    
    return {
        'ece': ece,
        'mce': mce,
        'weighted_rmse_calibration': weighted_rmse,
        'brier': brier,
        'calibration_slope': calibration_slope,
        'calibration_intercept': calibration_intercept,
        'calibration_slope_pvalue': calibration_slope_pvalue,
        'calibration_intercept_pvalue': calibration_intercept_pvalue,
        'hosmer_lemeshow_statistic': hl_stat,
        'hosmer_lemeshow_pvalue': hl_pvalue,
        'spiegelhalter_z': spiegelhalter_z,
        'spiegelhalter_pvalue': spiegelhalter_pvalue,
        'reliability_data': bin_stats,
        'n_bins': n_bins
    }


def bootstrap_calibration_metrics(predictions, patient_ids, labels, weights=None, n_bootstrap=1000, n_bins=10, random_seed=42):
    """
    Bootstrap calibration metrics at the patient level to account for within-patient correlation.
    
    Args:
        predictions (np.ndarray): Predicted probabilities per sample
        patient_ids (np.ndarray): Patient IDs for each sample (same length as predictions)
        labels (np.ndarray): Ground truth labels per sample
        weights (np.ndarray): Optional IPW weights for each sample
        n_bootstrap (int): Number of bootstrap resamples
        n_bins (int): Number of bins for calibration estimation
        random_seed (int): Seed for reproducibility
    
    Returns:
        dict: Bootstrap statistics with confidence intervals

    Developer:
        Samer A. Mohamed
    """
    np.random.seed(random_seed)

    # Default weights if not provided
    if weights is None:
        weights = np.ones_like(predictions)
    
    # Get unique patient IDs
    unique_patients = np.unique(patient_ids)
    n_patients = len(unique_patients)
    
    # Store bootstrap results
    bootstrap_results = {
        'ece': [], 'mce': [], 'weighted_rmse_calibration': [], 'brier': [],
        'calibration_slope': [], 'calibration_intercept': [],
        'hl_statistic': [], 'hl_pvalue': [],
        'spiegelhalter_z': [], 'spiegelhalter_pvalue': []
    }
    patient_index_map = {p: np.where(patient_ids == p)[0] for p in unique_patients}
    
    for i in tqdm(range(n_bootstrap), desc="Bootstrapping"):
        # Resample patients with replacement
        bootstrap_patients = np.random.choice(unique_patients, size=n_patients, replace=True)
        
        # Collect all samples from resampled patients
        indices = np.concatenate([patient_index_map[p] for p in bootstrap_patients])
        bootstrap_preds = predictions[indices]
        bootstrap_labels = labels[indices]
        bootstrap_weights = weights[indices]  # Carry weights with the resampled patients
        
        # Skip if too few samples for calibration
        if len(bootstrap_preds) < 100:
            continue
        
        # Compute metrics on bootstrap sample
        try:
            metrics = compute_calibration_metrics(bootstrap_preds, bootstrap_labels, 
                                                   weights=bootstrap_weights, n_bins=n_bins)
            bootstrap_results['ece'].append(metrics['ece'])
            bootstrap_results['mce'].append(metrics['mce'])
            bootstrap_results['weighted_rmse_calibration'].append(metrics['weighted_rmse_calibration'])
            bootstrap_results['brier'].append(metrics['brier'])
            bootstrap_results['calibration_slope'].append(metrics['calibration_slope'])
            bootstrap_results['calibration_intercept'].append(metrics['calibration_intercept'])
            bootstrap_results['hl_statistic'].append(metrics['hosmer_lemeshow_statistic'])
            bootstrap_results['hl_pvalue'].append(metrics['hosmer_lemeshow_pvalue'])
            bootstrap_results['spiegelhalter_z'].append(metrics['spiegelhalter_z'])
            bootstrap_results['spiegelhalter_pvalue'].append(metrics['spiegelhalter_pvalue'])
        except Exception as e:
            continue
    
    # Compute confidence intervals (2.5th and 97.5th percentiles)
    ci_lower = {k: np.percentile(v, 2.5) for k, v in bootstrap_results.items() if v}
    ci_upper = {k: np.percentile(v, 97.5) for k, v in bootstrap_results.items() if v}
    ci_median = {k: np.median(v) for k, v in bootstrap_results.items() if v}
    ci_std = {k: np.std(v) for k, v in bootstrap_results.items() if v}
    
    return {
        'point_estimates': compute_calibration_metrics(predictions, labels, weights=weights, n_bins=n_bins),
        'bootstrap': {
            'ece': {'mean': np.mean(bootstrap_results['ece']), 'std': np.std(bootstrap_results['ece']),
                    'ci_lower': ci_lower['ece'], 'ci_upper': ci_upper['ece']},
            'mce': {'mean': np.mean(bootstrap_results['mce']), 'std': np.std(bootstrap_results['mce']),
                    'ci_lower': ci_lower['mce'], 'ci_upper': ci_upper['mce']},
            'weighted_rmse_calibration': {'mean': np.mean(bootstrap_results['weighted_rmse_calibration']), 'std': np.std(bootstrap_results['weighted_rmse_calibration']),
                    'ci_lower': ci_lower['weighted_rmse_calibration'], 'ci_upper': ci_upper['weighted_rmse_calibration']},
            'brier': {'mean': np.mean(bootstrap_results['brier']), 'std': np.std(bootstrap_results['brier']),
                      'ci_lower': ci_lower['brier'], 'ci_upper': ci_upper['brier']},
            'calibration_slope': {'mean': np.mean(bootstrap_results['calibration_slope']), 
                                  'std': np.std(bootstrap_results['calibration_slope']),
                                  'ci_lower': ci_lower['calibration_slope'], 
                                  'ci_upper': ci_upper['calibration_slope']},
            'calibration_intercept': {'mean': np.mean(bootstrap_results['calibration_intercept']),
                                      'std': np.std(bootstrap_results['calibration_intercept']),
                                      'ci_lower': ci_lower['calibration_intercept'],
                                      'ci_upper': ci_upper['calibration_intercept']},
            'n_bootstrap_success': len(bootstrap_results['ece'])
        },
        'n_patients': n_patients,
        'n_samples': len(predictions)
    }


def plot_calibration_curve(metrics, save_path=None):
    """
    Create reliability diagram with confidence bands.
    
    Args:
        metrics: Output from compute_calibration_metrics or bootstrap_calibration_metrics
        save_path: Optional path to save the figure

    Developer:
        Samer A. Mohamed
    """
    
    reliability_data = metrics['reliability_data'] if 'reliability_data' in metrics else metrics['point_estimates']['reliability_data']
    
    bin_pred_means = [b['pred_mean'] for b in reliability_data]
    bin_true_means = [b['true_mean'] for b in reliability_data]
    bin_lower = [b['lower'] for b in reliability_data]
    bin_upper = [b['upper'] for b in reliability_data]
    
    plt.figure(figsize=(8, 8))
    
    # Perfect calibration line
    plt.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    
    # Reliability curve with confidence bands
    plt.fill_between(bin_pred_means, bin_lower, bin_upper, alpha=0.3, color='gray', label='95% CI')
    plt.plot(bin_pred_means, bin_true_means, 'b-o', markersize=6, linewidth=2, label='Model')
    
    plt.xlabel('Mean predicted probability')
    plt.ylabel('Observed proportion')
    plt.title('Reliability Diagram')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def evaluate_calibration(labels, predictions, patient_ids=None, weights=None, n_bootstrap=1000):
    """
    Main calibration evaluation function integrated with your cluster structure.
    
    Args:
        labels: Your cluster's ground truth labels
        predictions: Per-sample predictions from your model (cluster['output'])
        patient_ids: Patient IDs for bootstrapping (cluster['sub_id'])
        weights: Optional IPW weights for each sample
        n_bootstrap: Number of bootstrap resamples
    
    Returns:
        dict: Complete calibration results

    Developer:
        Samer A. Mohamed
    """
    # Extract labels
    if torch.is_tensor(labels):
        labels = labels.numpy()
    
    # Convert predictions to numpy if needed
    if torch.is_tensor(predictions):
        predictions = predictions.numpy()

    # Handle weights
    if weights is not None and torch.is_tensor(weights):
        weights = weights.numpy()
    
    # Get patient IDs for bootstrapping (if not provided, use index as proxy)
    if patient_ids is None:
        patient_ids = np.arange(len(predictions))
        print("Warning: No patient IDs provided. Using per-sample bootstrapping (may overestimate confidence).")
    else:
        if torch.is_tensor(patient_ids):
            patient_ids = patient_ids.numpy()
    
    # Compute calibration metrics with bootstrapping
    calibration_results = bootstrap_calibration_metrics(
        predictions, patient_ids, labels, weights=weights,
        n_bootstrap=n_bootstrap, n_bins=10
    )
    
    # Print summary
    print("\n" + "="*60)
    print("CALIBRATION EVALUATION")
    print("="*60)
    print(f"Patients: {calibration_results['n_patients']:,}")
    print(f"Samples: {calibration_results['n_samples']:,}")
    print()
    print("BRIER SCORE")
    print(f"  Point estimate: {calibration_results['point_estimates']['brier']:.4f}")
    print(f"  Bootstrap: {calibration_results['bootstrap']['brier']['mean']:.4f} "
          f"(95% CI: {calibration_results['bootstrap']['brier']['ci_lower']:.4f}–{calibration_results['bootstrap']['brier']['ci_upper']:.4f})")
    print()
    print("CALIBRATION ERRORS")
    print(f"  ECE: {calibration_results['point_estimates']['ece']:.4f} "
          f"(95% CI: {calibration_results['bootstrap']['ece']['ci_lower']:.4f}–{calibration_results['bootstrap']['ece']['ci_upper']:.4f})")
    print(f"  MCE: {calibration_results['point_estimates']['mce']:.4f} "
          f"(95% CI: {calibration_results['bootstrap']['mce']['ci_lower']:.4f}–{calibration_results['bootstrap']['mce']['ci_upper']:.4f})")
    print(f"  WEIGHTED RMSE: {calibration_results['point_estimates']['weighted_rmse_calibration']:.4f} "
          f"(95% CI: {calibration_results['bootstrap']['weighted_rmse_calibration']['ci_lower']:.4f}–{calibration_results['bootstrap']['weighted_rmse_calibration']['ci_upper']:.4f})")
    print()
    print("CALIBRATION-IN-THE-LARGE")
    print(f"  Slope: {calibration_results['point_estimates']['calibration_slope']:.3f} "
          f"(p={calibration_results['point_estimates']['calibration_slope_pvalue']:.4f})")
    print(f"  Intercept: {calibration_results['point_estimates']['calibration_intercept']:.3f} "
          f"(p={calibration_results['point_estimates']['calibration_intercept_pvalue']:.4f})")
    print()
    print("GOODNESS-OF-FIT TESTS")
    print(f"  Hosmer-Lemeshow: χ²={calibration_results['point_estimates']['hosmer_lemeshow_statistic']:.2f}, "
          f"p={calibration_results['point_estimates']['hosmer_lemeshow_pvalue']:.4f}")
    print(f"  Spiegelhalter: z={calibration_results['point_estimates']['spiegelhalter_z']:.3f}, "
          f"p={calibration_results['point_estimates']['spiegelhalter_pvalue']:.4f}")
    print("="*60)
    
    return calibration_results

# ==================== REGRESSION METRICS ====================

def get_stay_lengths(stay_ids):
    """
    Create a tensor where each element is the length of its associated stay.
    
    Args:
        stay_ids (torch.Tensor): 1D tensor of stay IDs (sorted, consecutive)
    
    Returns:
        torch.Tensor: Same shape as stay_ids, each element = length of that stay

    Developer:
        Samer A. Mohamed
    """
    # Count occurrences of each stay ID
    lengths = torch.bincount(stay_ids)
    
    # Map each ID to its count
    return lengths[stay_ids]

def compute_length_of_stay_metrics(predictions, labels, patient_ids, 
                                    weights=None, n_bootstrap=1000, random_seed=42,
                                    clinical_horizon=24.0):
    """
    Compute length-of-stay prediction metrics with patient-level bootstrapping.
    
    For each stratum within a cluster, all predictions of remaining length of stay
    are analysed at the prediction level to preserve the time-varying nature of
    the model's outputs. Patient-level bootstrapping accounts for within-patient
    correlation.
    
    Args:
        predictions (np.ndarray or torch.Tensor): Predicted remaining LoS (hours)
        labels (np.ndarray or torch.Tensor): Actual remaining LoS (hours)
        patient_ids (np.ndarray): Patient IDs for each prediction (same length)
        weights (np.ndarray): Pre-computed IPW weights for each prediction
        n_bootstrap (int): Number of bootstrap resamples (default: 1000)
        random_seed (int): Seed for reproducibility (default: 42)
        clinical_horizon (float): Hours threshold for clinical metrics (default: 24)
    
    Returns:
        dict: Dictionary containing:
            - point_estimates: Weighted metrics computed on full dataset
            - bootstrap: Bootstrap statistics with confidence intervals
            - n_patients: Number of unique patients
            - n_predictions: Total number of predictions
    
    Developer:
        Samer A. Mohamed
    """
    # Convert to numpy if needed
    if torch.is_tensor(predictions):
        predictions = predictions.numpy()
    if torch.is_tensor(labels):
        labels = labels.numpy()
    if torch.is_tensor(patient_ids):
        patient_ids = patient_ids.numpy()
    if weights is None:
        weights = np.ones_like(labels)
    if torch.is_tensor(weights):
        weights = weights.numpy()

    np.random.seed(random_seed)
    
    # Remove NaN/inf values if present
    valid_mask = ~(np.isnan(predictions) | np.isnan(labels) | np.isinf(predictions) | np.isinf(labels) | np.isnan(weights) | np.isinf(weights))
    predictions = predictions[valid_mask]
    labels = labels[valid_mask]
    patient_ids = patient_ids[valid_mask]
    weights = weights[valid_mask]
    
    if len(predictions) == 0:
        raise ValueError("No valid predictions after removing NaN/inf values")

    # Normalize weights to sum to number of samples 
    weights = weights / weights.mean()  # Preserves effective sample size
    
    # Get unique patients
    unique_patients = np.unique(patient_ids)
    n_patients = len(unique_patients)
    
    # Precompute patient index map for efficient bootstrap
    patient_index_map = {p: np.where(patient_ids == p)[0] for p in unique_patients}
    
    # Helper function to compute all metrics
    def compute_metrics(preds, labels_,  weights_):
        errors = preds - labels_
        abs_errors = np.abs(errors)
        squared_errors = errors ** 2
        ape = np.abs(errors / (labels_ + 1e-8)) * 100  # Percentage error, avoid division by zero

        total_weight = weights_.sum()
        
        return {
            'mean_signed_error': np.sum(weights_ * errors) / total_weight,
            'mae': np.sum(weights_ * abs_errors) / total_weight,
            'rmse': np.sqrt(np.sum(weights_ * squared_errors) / total_weight),
            'mape': np.sum(weights_ * ape) / total_weight,
            'clinical_within_24h': np.sum(weights_ * (abs_errors <= clinical_horizon)) / total_weight,
            'clinical_early_24h': np.sum(weights_ * (errors <= -clinical_horizon)) / total_weight,
            'clinical_late_24h': np.sum(weights_ * (errors >= clinical_horizon)) / total_weight,
            'n_samples': len(preds),
            'total_weight': total_weight
        }
    
    # Weighted point estimates on full dataset
    point_estimates = compute_metrics(predictions, labels, weights)
    
    # Bootstrap storage
    bootstrap_results = {
        'mean_signed_error': [],
        'mae': [],
        'rmse': [],
        'mape': [],
        'clinical_within_24h': [],
        'clinical_early_24h': [],
        'clinical_late_24h': []
    }
    
    for _ in tqdm(range(n_bootstrap), desc="Bootstrapping"):
        # Resample patients with replacement
        bootstrap_patients = np.random.choice(unique_patients, size=n_patients, replace=True)
        
        # Collect all predictions from resampled patients
        indices = np.concatenate([patient_index_map[p] for p in bootstrap_patients])
        bootstrap_preds = predictions[indices]
        bootstrap_labels = labels[indices]
        bootstrap_weights = weights[indices]
        
        # Skip if too few samples
        if len(bootstrap_preds) < 10:
            continue
        
        # Compute metrics on bootstrap sample
        try:
            metrics = compute_metrics(bootstrap_preds, bootstrap_labels, bootstrap_weights)
            for key in bootstrap_results.keys():
                bootstrap_results[key].append(metrics[key])
        except Exception:
            continue
    
    # Check for successful bootstrap iterations
    n_success = len(bootstrap_results['mae'])
    if n_success == 0:
        return {'error': 'No successful bootstrap iterations', 'point_estimates': point_estimates}
    
    # Compute bootstrap confidence intervals (percentile method)
    bootstrap_summary = {}
    for key in bootstrap_results.keys():
        values = np.array(bootstrap_results[key])
        bootstrap_summary[key] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'ci_lower': np.percentile(values, 2.5),
            'ci_upper': np.percentile(values, 97.5),
            'median': np.median(values)
        }
    bootstrap_summary['n_bootstrap_success'] = n_success
    
    return {
        'point_estimates': point_estimates,
        'bootstrap': bootstrap_summary,
        'n_patients': n_patients,
        'n_predictions': len(predictions),
        'clinical_horizon_hours': clinical_horizon
    }


def print_length_of_stay_report(metrics, cluster_name='All Stays', decimals=2):
    """
    Pretty-print the length-of-stay metrics report.
    
    Args:
        metrics: Output from compute_length_of_stay_metrics
        cluster_name (str): Name of the cluster
        decimals: Number of decimal places for output

    Returns:
        N/A

    Developer:
        Samer A. Mohamed
    """
    if 'error' in metrics:
        print(f"ERROR: {metrics['error']}")
        return
    
    fmt = f"{{:.{decimals}f}}"
    
    print("=" * 70)
    print(f"LENGTH-OF-STAY PREDICTION METRICS For {cluster_name}")
    print("=" * 70)
    print(f"\nDataset: {metrics['n_predictions']} predictions from {metrics['n_patients']} patients")
    print(f"Clinical horizon: {metrics['clinical_horizon_hours']:.0f} hours")
    
    print("\n" + "-" * 70)
    print("POINT ESTIMATES (Full Dataset)")
    print("-" * 70)
    
    pe = metrics['point_estimates']
    print(f"Mean Signed Error (MSE):     {fmt.format(pe['mean_signed_error']):>10} hours")
    print(f"Mean Absolute Error (MAE):   {fmt.format(pe['mae']):>10} hours")
    print(f"Root Mean Squared Error:     {fmt.format(pe['rmse']):>10} hours")
    print(f"Mean Absolute Percentage:    {fmt.format(pe['mape']):>10} %")
    print()
    print("CLINICAL METRICS (within ±{}h):".format(int(metrics['clinical_horizon_hours'])))
    print(f"  Within {metrics['clinical_horizon_hours']:.0f}h:        {fmt.format(pe['clinical_within_24h']*100):>10} %")
    print(f"  >={metrics['clinical_horizon_hours']:.0f}h early (risk): {fmt.format(pe['clinical_early_24h']*100):>10} %")
    print(f"  >={metrics['clinical_horizon_hours']:.0f}h late (resource): {fmt.format(pe['clinical_late_24h']*100):>10} %")
    
    print("\n" + "-" * 70)
    print("BOOTSTRAP 95% CONFIDENCE INTERVALS (Patient-level, n={})".format(
        metrics['bootstrap']['n_bootstrap_success']))
    print("-" * 70)
    
    for key, value in metrics['bootstrap'].items():
        if key == 'n_bootstrap_success':
            continue
        print(f"{key.replace('_', ' ').title():<25}: "
              f"{fmt.format(value['ci_lower']):>8} to {fmt.format(value['ci_upper']):>8}  "
              f"(mean: {fmt.format(value['mean'])})")
    
    print("\n" + "=" * 70)
    print("INTERPRETATION NOTES")
    print("=" * 70)
    print("• Mean Signed Error (MSE): Negative = systematic overprediction (predicting longer stays)")
    print("                         Positive = systematic underprediction (predicting shorter stays)")
    print("• Early predictions (>24h early): Safety concern → risk of premature discharge")
    print("• Late predictions (>24h late): Resource concern → potential bed blocking")
    print("=" * 70)

# ==================== SUBGROUP HELPERS ====================

from sklearn.linear_model import LogisticRegression
from itertools import combinations

def create_ethnicity_subgroups(ethnicity_tensor, min_group_size=2000):
    """
    Create ethnicity subgroups by merging small categories until each subgroup
    has at least min_group_size patients (or as large as possible).
    
    Args:
        ethnicity_tensor: Tensor of ethnic codes (e.g., 1,2,3,4,5)
        min_group_size: Minimum desired subgroup size
    
    Returns:
        dict: Subgroup name -> mask tensor
        dict: Mapping from original codes to subgroup names

    Developer:
        Samer A. Mohamed
    """
    # Get unique ethnicity codes and their counts
    unique_codes, counts = torch.unique(ethnicity_tensor, return_counts=True)
    n_codes = len(unique_codes)
    
    # Convert to lists for easier manipulation
    codes = unique_codes.tolist()
    counts = counts.tolist()
    
    # Create mapping from original code to subgroup name
    code_to_subgroup = {}
    
    # Separate groups that are already large enough
    large_groups = []
    small_groups = []
    
    for code, count in zip(codes, counts):
        if count >= min_group_size:
            large_groups.append((code, count))
        else:
            small_groups.append((code, count))
    
    # Sort small groups by count (descending) for better merging
    small_groups.sort(key=lambda x: x[1], reverse=True)
    
    # Create subgroups by merging small groups
    subgroups = {}
    subgroup_masks = {}
    
    # Handle large groups first (keep them separate)
    for code, count in large_groups:
        subgroup_name = f"ethnicity_{code}"
        subgroups[subgroup_name] = {
            'codes': [code],
            'count': count,
            'mask': ethnicity_tensor == code
        }
        code_to_subgroup[code] = subgroup_name
    
    # Merge small groups
    if small_groups:
        merged_codes = []
        merged_count = 0
        subgroup_idx = 1
        
        for code, count in small_groups:
            merged_codes.append(code)
            merged_count += count
            code_to_subgroup[code] = f"ethnicity_other_{subgroup_idx}"
            
            # If we've reached min_group_size, finalize this merged group
            if merged_count >= min_group_size:
                # Create mask for this merged group
                mask = torch.zeros_like(ethnicity_tensor, dtype=torch.bool)
                for c in merged_codes:
                    mask = mask | (ethnicity_tensor == c)
                
                subgroup_name = f"ethnicity_other_{subgroup_idx}"
                subgroups[subgroup_name] = {
                    'codes': merged_codes.copy(),
                    'count': merged_count,
                    'mask': mask
                }
                
                # Reset for next group
                merged_codes = []
                merged_count = 0
                subgroup_idx += 1
        
        # Handle any remaining small groups (if they don't reach min_group_size)
        if merged_codes:
            # Try to add to an existing "other" group or create a final merged group
            # Option 1: Merge with the last merged group if it exists
            if subgroup_idx > 1:
                last_group = f"ethnicity_other_{subgroup_idx - 1}"
                for c in merged_codes:
                    subgroups[last_group]['mask'] = subgroups[last_group]['mask'] | (ethnicity_tensor == c)
                    subgroups[last_group]['codes'].append(c)
                    subgroups[last_group]['count'] += merged_count
                    code_to_subgroup[c] = last_group
            else:
                # All groups are small - create one combined group
                mask = torch.zeros_like(ethnicity_tensor, dtype=torch.bool)
                for c in merged_codes:
                    mask = mask | (ethnicity_tensor == c)
                
                subgroup_name = "ethnicity_other_combined"
                subgroups[subgroup_name] = {
                    'codes': merged_codes,
                    'count': merged_count,
                    'mask': mask
                }
                for c in merged_codes:
                    code_to_subgroup[c] = subgroup_name
    
    return subgroups, code_to_subgroup

def generate_ipw_weights(subgroup_indicator, covariates, truncate_percentile=99):
    """
    Generate Inverse Probability Weights (IPW) for subgroup fairness analysis.
    
    For each patient, computes:
        w = P(group=k) / P(group=k | X_p)
    
    Where:
        - P(group=k) is the marginal probability (prevalence) of the subgroup
        - P(group=k | X_p) is the propensity score from logistic regression
    
    Args:
        subgroup_indicator (np.ndarray): Binary array (0 or 1) indicating subgroup membership
        covariates (np.ndarray): 2D array of confounding variables (n_patients × n_features)
        truncate_percentile (float): Percentile threshold for truncation (default: 99)
    
    Returns:
        dict: Contains:
            - weights (np.ndarray): IPW weights for each patient
            - truncated (bool): Whether truncation was applied
            - propensity_scores (np.ndarray): Raw propensity scores
            - prevalence (float): Marginal probability P(group=1)
            - truncation_limit (float): Upper bound used for truncation
    
    Developer:
        Samer A. Mohamed
    """
    # Input validation
    if len(subgroup_indicator) != len(covariates):
        raise ValueError(f"Length mismatch: subgroup_indicator ({len(subgroup_indicator)}) vs covariates ({len(covariates)})")
    
    # Get unique groups (should be 0 and 1)
    unique_groups = np.unique(subgroup_indicator)
    if not np.array_equal(unique_groups, np.array([0, 1])):
        raise ValueError(f"Subgroup indicator must contain 0 and 1 only. Found: {unique_groups}")
    
    # Calculate marginal probability P(group=1)
    prevalence = subgroup_indicator.mean()
    p_group_0 = 1 - prevalence
    p_group_1 = prevalence
    
    # Fit logistic regression to get propensity scores P(group=1 | X)
    prop_model = LogisticRegression(max_iter=1000, random_state=42)
    prop_model.fit(covariates, subgroup_indicator)
    propensity_scores = prop_model.predict_proba(covariates)[:, 1]  # P(group=1 | X)
    
    # Calculate inverse probability weights
    # w = P(group=k) / P(group=k | X)
    weights = np.where(
        subgroup_indicator == 1,
        p_group_1 / propensity_scores,
        p_group_0 / (1 - propensity_scores)
    )
    
    # Truncate at specified percentile to mitigate extreme values
    truncation_limit = np.percentile(weights, truncate_percentile)
    truncated = np.any(weights > truncation_limit)
    weights = np.minimum(weights, truncation_limit)
    
    # Normalize within each subgroup to preserve effective sample size
    for group in [0, 1]:
        mask = subgroup_indicator == group
        if mask.sum() > 0:
            group_mean = weights[mask].mean()
            if group_mean > 0:
                weights[mask] = weights[mask] / group_mean
            else:
                # Fallback: uniform weights for this subgroup
                weights[mask] = 1.0
    
    return {
        'weights': weights,
        'truncated': truncated,
        'propensity_scores': propensity_scores,
        'prevalence': prevalence,
        'truncation_limit': truncation_limit,
        'n_patients': len(weights),
        'n_group_0': (subgroup_indicator == 0).sum(),
        'n_group_1': (subgroup_indicator == 1).sum()
    }

def generate_ipw_weights_multigroup(group_indicator, covariates, truncate_percentile=99):
    """
    Generate Inverse Probability Weights (IPW) for subgroup fairness analysis
    with MULTIPLE groups (>2).
    
    For each patient belonging to group k:
        w = P(group = k) / P(group = k | X_p)
    
    Args:
        group_indicator (np.ndarray): Integer array with values 0, 1, 2, ..., K-1
        covariates (np.ndarray): 2D array of confounding variables (n_patients × n_features)
        truncate_percentile (float): Percentile threshold for truncation (default: 99)
    
    Returns:
        dict: Contains:
            - weights (np.ndarray): IPW weights for each patient
            - truncated (bool): Whether truncation was applied
            - propensity_scores (np.ndarray): Raw multinomial propensity scores (n_patients × n_groups)
            - group_prevalences (dict): Marginal probability P(group=k) for each group
            - truncation_limit (float): Upper bound used for truncation
    
    Developer:
        Samer A. Mohamed
    """
    
    # Input validation
    if len(group_indicator) != len(covariates):
        raise ValueError(f"Length mismatch: group_indicator ({len(group_indicator)}) vs covariates ({len(covariates)})")
    
    # Get unique groups
    unique_groups = np.unique(group_indicator)
    n_groups = len(unique_groups)
    
    if n_groups == 2:
        # Use binary version for efficiency
        return generate_ipw_weights(group_indicator, covariates, truncate_percentile)
    
    # Calculate marginal probabilities P(group = k)
    n_patients = len(group_indicator)
    group_prevalences = {k: (group_indicator == k).mean() for k in unique_groups}
    
    # Fit multinomial logistic regression to get P(group = k | X)
    # Note: sklearn's LogisticRegression with multi_class='multinomial' handles >2 classes
    prop_model = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial')
    prop_model.fit(covariates, group_indicator)
    
    # Get propensity scores for all groups (n_patients × n_groups)
    propensity_scores = prop_model.predict_proba(covariates)  # Shape: (n_patients, n_groups)
    
    # Calculate inverse probability weights
    weights = np.zeros(n_patients)
    for i, group in enumerate(group_indicator):
        group_idx = np.where(unique_groups == group)[0][0]  # Find index of this group in unique_groups
        p_group = group_prevalences[group]
        p_group_given_X = propensity_scores[i, group_idx]
        weights[i] = p_group / (p_group_given_X + 1e-8)  # Avoid division by zero
    
    # Truncate at specified percentile to mitigate extreme values
    truncation_limit = np.percentile(weights, truncate_percentile)
    truncated = np.any(weights > truncation_limit)
    weights = np.minimum(weights, truncation_limit)
    
    # Normalize within each subgroup to preserve effective sample size
    for group in unique_groups:
        mask = group_indicator == group
        if mask.sum() > 0:
            group_mean = weights[mask].mean()
            if group_mean > 0:
                weights[mask] = weights[mask] / group_mean
            else:
                weights[mask] = 1.0
    
    return {
        'weights': weights,
        'truncated': truncated,
        'propensity_scores': propensity_scores,
        'group_prevalences': group_prevalences,
        'unique_groups': unique_groups.tolist(),
        'n_groups': n_groups,
        'truncation_limit': truncation_limit,
        'n_patients': n_patients,
        'group_counts': {k: (group_indicator == k).sum() for k in unique_groups}
    }

def check_covariate_balance_multigroup(group_indicator, covariates, covariate_names=None, weights=None, threshold=0.1):
    """
    Verify covariate balance between all pairs of subgroups using standardized mean differences (SMD).
    
    Args:
        group_indicator (np.ndarray): Integer array with values 0, 1, 2, ..., K-1
        covariates (np.ndarray): 2D array of covariates (n_patients × n_features)
        covariate_names (list): Optional names for each covariate
        weights (np.ndarray): Optional IPW weights to apply before checking balance
        threshold (float): SMD threshold for balance (default: 0.1)
    
    Returns:
        dict: Contains:
            - pairwise_smd_before (dict): SMD for each covariate and each pair before weighting
            - pairwise_smd_after (dict): SMD after weighting (if weights provided)
            - balanced (bool): Whether ALL pairwise |SMD| < threshold after weighting
            - summary_table (pd.DataFrame): Summary of balance metrics
    
    Developer:
        Samer A. Mohamed
    """
    
    unique_groups = np.unique(group_indicator)
    n_features = covariates.shape[1]
    
    if covariate_names is None:
        covariate_names = [f"Covariate_{i}" for i in range(n_features)]
    
    # Helper function to compute SMD between two groups
    def compute_smd(group0_mask, group1_mask, w=None):
        """Compute weighted SMD between two groups."""
        if w is not None:
            # Normalize weights within each group
            w0 = w[group0_mask] / (w[group0_mask].mean() + 1e-8)
            w1 = w[group1_mask] / (w[group1_mask].mean() + 1e-8)
            
            weighted_mean0 = np.sum(w0[:, None] * covariates[group0_mask], axis=0) / w0.sum()
            weighted_mean1 = np.sum(w1[:, None] * covariates[group1_mask], axis=0) / w1.sum()
            
            weighted_var0 = np.sum(w0[:, None] * (covariates[group0_mask] - weighted_mean0)**2, axis=0) / w0.sum()
            weighted_var1 = np.sum(w1[:, None] * (covariates[group1_mask] - weighted_mean1)**2, axis=0) / w1.sum()
        else:
            weighted_mean0 = covariates[group0_mask].mean(axis=0)
            weighted_mean1 = covariates[group1_mask].mean(axis=0)
            weighted_var0 = covariates[group0_mask].var(axis=0)
            weighted_var1 = covariates[group1_mask].var(axis=0)
        
        pooled_std = np.sqrt((weighted_var0 + weighted_var1) / 2)
        smd = (weighted_mean1 - weighted_mean0) / (pooled_std + 1e-8)
        return smd
    
    # Compute SMD for each pair of groups
    pairs = list(combinations(unique_groups, 2))
    
    smd_before = {}
    smd_after = {} if weights is not None else None
    
    for pair in pairs:
        group0_mask = group_indicator == pair[0]
        group1_mask = group_indicator == pair[1]
        
        pair_name = f"{pair[0]} vs {pair[1]}"
        
        # Before weighting
        smd_before[pair_name] = compute_smd(group0_mask, group1_mask, w=None)
        
        # After weighting (if weights provided)
        if weights is not None:
            smd_after[pair_name] = compute_smd(group0_mask, group1_mask, w=weights)
    
    # Check balance (all pairwise SMDs < threshold)
    if weights is not None:
        all_smd_values = np.concatenate([list(smd_after[pair].values()) for pair in smd_after.keys()])
        balanced = np.all(np.abs(all_smd_values) < threshold)
    else:
        all_smd_values = np.concatenate([list(smd_before[pair].values()) for pair in smd_before.keys()])
        balanced = np.all(np.abs(all_smd_values) < threshold)
    
    # Create summary table
    rows = []
    for pair_name in smd_before.keys():
        for i, cov_name in enumerate(covariate_names):
            row = {
                'Pair': pair_name,
                'Covariate': cov_name,
                'SMD_before': smd_before[pair_name][i]
            }
            if smd_after is not None:
                row['SMD_after'] = smd_after[pair_name][i]
            rows.append(row)
    
    summary_table = pd.DataFrame(rows)
    
    return {
        'pairwise_smd_before': smd_before,
        'pairwise_smd_after': smd_after,
        'balanced': balanced,
        'balance_threshold': threshold,
        'summary_table': summary_table
    }
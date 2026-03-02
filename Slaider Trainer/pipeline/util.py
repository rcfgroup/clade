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


# ==================== POSTPROCESSING ====================

def postprocess_to_torch_format(dataset, task_csv_dir, save_train_dir, save_test_dir):
    """
    Convert all CSV files to PyTorch tensors for training/internal evaluation.
    
    Args:
        dataset (str): {'MIMIC4', 'CAPAI', etc.}
        task_csv_dir (str): Directory from which to retrieve task preprocessed csv files.
        save_train_dir (str): Directory to which training tensors are saved.
        save_test_dir (str): Directory to which test tensors are saved.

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
                'y_m': [],
                'y_d': [],
                'y_los': []
            }
        }, 
        'val': 
        {
            'features':
            {},
            'labels': 
            {
                'y_m': [],
                'y_d': [],
                'y_los': []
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
                'y_los': []
            }
        }
    }
    splits = list(dataset_data.keys())

    # Processing csv files
    print(f'LOG: processing raw training task dataset files into usable torch files...')
    for split in splits:
        # Get unique episodes within the list file
        print(f'LOG: Handling {split} split...')
        list_file = pd.read_csv(os.path.join(task_csv_dir, dataset, split + '_listfile.csv'))                       # Read the split's list file
        list_file.columns = list_file.columns.str.lower()                                                           # Confirm list file columns are lowercase
        unique_episodes = list_file['episode_file'].unique()                                                        # Unique episodes/stays within file
        order_count = 0                                                                                             # Episode order within split

        # Loop over episodes
        for episode in unique_episodes:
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

                # Demographic/static features
                static_feature_cols = [feat for feat in list_file.columns if feat not in ['episode_file', 
                    'timer', 'stay_id', 'hadm_id', 'y_m', 'y_d', 'y_los']]                                          # Include static features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable static features: {static_feature_cols}')

                # Construct static data dictionary
                dataset_data['train']['features']['static'] = {key: [] for key in static_feature_cols}
                dataset_data['val']['features']['static'] = {key: [] for key in static_feature_cols}
                dataset_data['test']['features']['static'] = {key: [] for key in static_feature_cols}

                # Labels
                label_cols = ['y_m', 'y_d', 'y_los']                                                                # Include desired tasks that are recognized by the csv file

                # Vital signs
                dynamic_feature_cols = [col for col in dynamic_features_df.columns 
                        if col != 'Hours']                                                                          # Include desired features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable vital signs: {dynamic_feature_cols}')

                # Construct dynamic data dictionary
                dataset_data['train']['features']['dynamic'] = {key: [] for key in dynamic_feature_cols}
                dataset_data['val']['features']['dynamic'] = {key: [] for key in dynamic_feature_cols}
                dataset_data['test']['features']['dynamic'] = {key: [] for key in dynamic_feature_cols}

                # Initialize metadata with feature information
                dataset_data['train']['metadata'] = {
                    'dataset_name': dataset,
                    'creation_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'static_features': {
                        'names': static_feature_cols,
                        'count': len(static_feature_cols),
                        'description': 'Patient demographic/static variables (one per episode)'
                    },
                    'dynamic_features': {
                        'names': dynamic_feature_cols,
                        'count': len(dynamic_feature_cols),
                        'description': 'Vital signs/time-varying measurements (per timepoint)'
                    },
                    'labels': {
                        'names': ['mortality, deterioration, length-of-stay'],
                        'original_columns': label_cols,
                        'count': 3,
                        'tasks': {
                            'mortality': 'Binary classification: patient mortality (0=survived, 1=died)',
                            'deterioration': 'Binary classification: patient deterioration (0=stable, 1=deteriorated)',
                            'los': 'Regression: length of stay in hours'
                        },
                        'description': 'Labels are flattened 1D tensors (one value per timepoint)'
                    },
                    'data_structure': {
                        'features': {
                            'dynamic': 'List of tensors, each shape (episode_length, n_dynamic_features)',
                            'static': 'Dictionary of lists, each list length = n_episodes'
                        },
                        'labels': 'Dictionary of 1D tensors, total length = sum of all episode_lengths',
                        'metadata': 'This dictionary with dataset information'
                    }
                }
                
                # Copy metadata to other splits
                dataset_data['val']['metadata'] = dataset_data['train']['metadata'].copy()
                dataset_data['test']['metadata'] = dataset_data['train']['metadata'].copy()

            # Episode dataframes
            merged_static_label_df_episode = list_file[list_file['episode_file']==episode][['timer'] \
                + static_feature_cols + label_cols]

            # Merge dataframes to maintain order
            merged = pd.merge(dynamic_features_df.sort_values('Hours'), merged_static_label_df_episode, left_on='Hours', 
                right_on='timer', how='inner').drop(columns=['Hours', 'timer']) 

            # Add to dictionary
            dataset_data[split]['episode_order'].append(order_count)                                                # Append episode order
            for key in static_feature_cols:
                dataset_data[split]['features']['static'][key].append(torch.tensor(merged[key].values[0],
                    dtype=torch.float32))                                                                           # Separate demographic variables for episode
            for key in label_cols:
                dataset_data[split]['labels'][key].append(merged[key].values)                                       # Separate labels for episode
            for key in dynamic_feature_cols:
                dataset_data[split]['features']['dynamic'][key].append(torch.tensor(merged[key].values,
                    dtype=torch.float32))                                                                           # Separate dynamic variables/vital signs for episode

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
            dataset_data[split]['features']['static'][key] = torch.stack(dataset_data[split]['features']['static'][key], dim=0).unsqueeze(1)

        if split == 'train' or split == 'val':
            print(f'LOG: {split} split saved to: {os.path.join(save_train_dir, dataset, split + ".pt")}')
            torch.save(dataset_data[split], os.path.join(save_train_dir, dataset, split + ".pt"))
        else:
            print(f'LOG: {split} split saved to: {os.path.join(save_test_dir, dataset, split + ".pt")}')
            torch.save(dataset_data[split], os.path.join(save_test_dir, dataset, split + ".pt"))


def one_hot_encode(self, feat, categ_max):
    """
    Encode categorical features using one-hot encoding.
    
    Args:
        feat (torch.Tensor): 1D feature tensor containing integer categorical values 
                              in range [0, categ_max].
        categ_max (int): Maximum categorical value (inclusive). Number of classes = categ_max + 1.
    
    Returns:
        encoded_feat (torch.Tensor): One-hot encoded tensor of shape (len(feat), categ_max + 1)
                                      with dtype float32.
    
    Raises:
        ValueError: If feat contains values outside [0, categ_max].
        TypeError: If feat is not a torch.Tensor or not 1D.
    
    Developer:
        Samer A. Mohamed.
    """
    
    # Input validation
    if not isinstance(feat, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(feat).__name__}")
    
    if feat.dim() != 1:
        raise ValueError(f"Expected 1D tensor, got {feat.dim()}D")
    
    if categ_max < 0:
        raise ValueError(f"categ_max must be >= 0, got {categ_max}")
    
    # Check if values are within range
    if feat.min() < 0 or feat.max() > categ_max:
        raise ValueError(f"feat values must be in [0, {categ_max}]. "
                         f"Got min={feat.min()}, max={feat.max()}")
    
    # Number of classes = categ_max + 1
    num_classes = categ_max + 1
    
    # Convert to long if needed
    if feat.dtype not in [torch.long, torch.int64]:
        feat = feat.int64()
    
    # Create one-hot encoding
    encoded_feat = F.one_hot(feat, num_classes=num_classes)
    
    # Convert to float32 (default for neural networks)
    encoded_feat = encoded_feat.float()
    
    return encoded_feat
    
def normalize(self, feat, mean=None, sigma=None):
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
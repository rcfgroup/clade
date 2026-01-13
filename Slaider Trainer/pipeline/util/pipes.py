"""
Developed on Wed December 24 2025

Description:

This code defines pipeline classes for SLAIDER's models.

Each pipeline handles dataset postprocessing, loading, training and inference.

@developer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import pandas as pd
import torch
from pathlib import Path
import glob
import os
import warnings
import re
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from models import LSTM


# ==================== POSTPROCESSING ====================

def postprocess_to_torch_format(dataset, static_feats, dynamic_feats, tasks, save_dir, NORMALIZE_STAT = True, 
    ENCODE_STAT = True):
    """
    Convert all CSV files to PyTorch tensors once.
    
    Args:
        dataset (str): {'MIMIC4', 'CAPAI', etc.}
        static_feats (list): list of strings representing desired static features (age, gender, etc.)
        dynamic_feats (list): list of strings representing desired dynamic features (vital signs)
        tasks (list): list of strings of specific tasks
        save_dir (str): Where to save processed tensors
        NORMALIZE_STAT (bool): Whether or not to normalize continuous static variables
        ENCODE_STAT (bool): Whether or not to apply one-hot encoding to discrete static variables

    Developer:
        Samer A. Mohamed.
    """
    
    # Change task names to match task files nomenclature
    for i, task in enumerate(tasks):
        if task.lower() == 'los':
            tasks[i] = 'y_los'
        elif task.lower() == 'mortality':
            tasks[i] = 'y_m'
        elif task.lower() == 'deterioration':
            tasks[i] = 'y_d'
    if any(task not in ['los', 'mortality', 'deterioration'] for task in tasks):
        raise ValueError(f"You have provided a wrong task, choose from: los, mortality, deterioration")

    # Specify dataset directories
    dir = os.path.abspath(__file__)
    parent_dir = os.path.dirname(dir)                                                                               # Up one
    grandparent_dir = os.path.dirname(parent_dir)                                                                   # Up two
    ggrandparent_dir = os.path.dirname(grandparent_dir)                                                             # Up three
    dsDirectory = os.path.join(ggrandparent_dir, 'Slaider Preprocessor', 
        'Task Datasets', dataset.upper())
    if not os.path.exists(dsDirectory):
        raise FileNotFoundError(f"Directory does not exist: {dsDirectory}")
    if not os.path.isdir(dsDirectory):
        raise NotADirectoryError(f"Path exists but is not a directory: {dsDirectory}")

    # Make save directory
    os.makedirs(save_dir, exist_ok=True)

    # Load resource files
    with open(parent_dir + '/resources/static_feats_info.json', 'r', encoding='utf-8') as f:
        static_feats_info = json.load(f)  # Properties of static features
    
    # Access split list files
    splits = ['train', 'val', 'test']
    dataset_data = {}
    print(f'LOG: grouping task dataset files into usable torch files...')
    for split in splits:
        # Get unique episodes within the list file
        print(f'LOG: Handling {split} split...')
        list_file = pd.read_csv(os.path.join(dsDirectory, split + '_listfile.csv'))                                 # Read the list file
        list_file.columns = list_file.columns.str.lower()                                                           # Confirm list file columns are lowercase
        unique_episodes = list_file['episode_file'].unique()                                                        # Unique episodes/stays within file

        # Loop over episodes
        dynamic_features_list = []
        static_features_list = []
        label_list = []
        for episode in unique_episodes:
            # Vital signs/dynamic features
            if split == 'train' or split == 'val':
                dynamic_features_df = pd.read_csv(os.path.join(dsDirectory, 'train', episode))                      # Read episode vital signs raw file
            else:
                dynamic_features_df = pd.read_csv(os.path.join(dsDirectory, 'test', episode))                       # Read episode vital signs raw file
                
            # Run only once, since this repeats for each episode
            if split == splits[0] and episode == unique_episodes[0]:
                # Demographic/static features
                static_feature_cols = [feat for feat in static_feats if feat in list_file.columns]                  # Include desired features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable static features: {static_feature_cols}')

                # Labels
                label_cols = [col for col in tasks if col in list_file.columns]                                     # Include desired tasks that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable labels/tasks: {label_cols}')

                # Vital signs
                dynamic_feature_cols = [col for col in dynamic_features_df.columns 
                        if re.sub(r'[_0-9]', '', col).lower() in [f.lower() for f in dynamic_feats]]                # Include desired features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable vital signs: {dynamic_feature_cols}')

            # Episode dataframes
            merged_static_label_df_episode = list_file[list_file['episode_file']==episode][['timer'] \
                + static_feature_cols + label_cols]
            dynamic_df_episode = dynamic_features_df[['Hours'] + dynamic_feature_cols]

            # Merge dataframes to maintain order
            merged = pd.merge(dynamic_df_episode, merged_static_label_df_episode, left_on='Hours', 
                right_on='timer', how='inner')

            # Add to whole dataframes
            static_features_list.append(merged[static_feature_cols])                                                # Separate demographic variables for episode
            label_list.append(merged[label_cols])                                                                   # Separate labels for episode 
            dynamic_features_list.append(merged[dynamic_feature_cols])                                              # Separate vital signs for episode

        # Combine list dataframes
        static_df_split = pd.concat(static_features_list, ignore_index=True)
        dynamic_df_split = pd.concat(dynamic_features_list, ignore_index=True)
        label_df_split = pd.concat(label_list, ignore_index=True)

        # Post processing
        if NORMALIZE_STAT:
            cont = [f for f in static_feature_cols if not static_feats_info["is_categorical_feat"][f]]
            static_df_split[cont] = static_df_split[cont].apply(
                lambda col: (col - col.mean()) / col.std()
            )
        if ENCODE_STAT:
            categ = [f for f in static_feature_cols if static_feats_info["is_categorical_feat"][f]]
            static_df_split = pd.get_dummies(static_df_split, columns=categ)

        # Convert to tensor
        static_tensor = torch.tensor(static_df_split.values, dtype=torch.float32)
        dynamic_tensor = torch.tensor(dynamic_df_split.values, dtype=torch.float32)

        # Save split data
        labels_dict = {}
        for task in label_cols:
            labels_dict[task] = torch.tensor(label_df_split[task].values, 
                dtype=torch.float32)
        
        dataset_data[split] = {
            # Feature families
            'features': {
                'static': static_tensor,
                'dynamic': dynamic_tensor
            },
            
            # Labels for different tasks
            'labels': labels_dict
        }

    print(f'LOG: dataset saved to: {os.path.join(save_dir, dataset + ".pt")}')
    torch.save(dataset_data, os.path.join(save_dir, dataset + ".pt"))


# ==================== LOAD PREPROCESSED DATA ====================

class PostprocessedDataset(torch.utils.data.Dataset):
    """Lightning-fast dataset from preprocessed tensors."""
    
    def __init__(self, data_path):
        self.data = torch.load(data_path)
    
    def __len__(self):
        return len(self.data['features'])
    
    def __getitem__(self, idx):
        return {
            'features': self.data['features'][idx],
            'length': self.data['lengths'][idx],
            'labels': self.data['labels'][idx]
        }

def collate_fn(batch):
    """Pad sequences in batch to max length in that batch."""
    features = [item['features'] for item in batch]
    lengths = torch.tensor([item['length'] for item in batch])
    labels = torch.stack([item['labels'] for item in batch])
    
    # Pad sequences
    padded_features = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
    
    return {
        'features': padded_features,  # [batch, max_len, features]
        'lengths': lengths,           # [batch]
        'labels': labels              # [batch, num_tasks]
    }

class PneumoniaLSTM():

    def __init__(self, ds_path, static_feats={'age': False, 'gender': True, 'race': True}):
        self._torch_dataset_dir = ds_path
        self._static_feat_names = static_feats

    def lstm_collate_fn(batch):
        """
        Collate function for variable length sequences.
        Pads sequences to same length for batching.
        """

        # Unzip batch
        features, labels, lengths = zip(*batch)
        
        # Pad sequences
        features_padded = torch.nn.utils.rnn.pad_sequence(
            features, 
            batch_first=True,
            padding_value=0.0
        )                                                                                                           # [batch_size, max_seq_len, feature_dim]
        
        # Stack labels (handle both per-episode and per-timestep)
        if labels[0].dim() == 0:  # Single label per episode
            labels_stacked = torch.stack(labels)
        else:  # Per-timestep labels
            labels_padded = torch.nn.utils.rnn.pad_sequence(
                labels,
                batch_first=True,
                padding_value=-1.0  # Different padding for labels
            )
            labels_stacked = labels_padded
        
        # Convert lengths to tensor
        lengths_tensor = torch.tensor(lengths, dtype=torch.long)
        
        return features_padded, labels_stacked, lengths_tensor

    def train_lstm_model(dataset_data, model, config):
        """
        Main training function.
        
        Args:
            dataset_data: Your loaded dataset dict
            model: LSTM model instance
            config: Training configuration dict
        """

        # Configuration
        device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        batch_size = config.get('batch_size', 32)
        num_epochs = config.get('num_epochs', 50)
        learning_rate = config.get('learning_rate', 0.001)
        task = config.get('task', 'y_m')
        
        # Move model to device
        model = model.to(device)
        
        # Create datasets
        train_dataset = PneumoniaLSTMDataset(dataset_data, split='train', task=task)
        val_dataset = PneumoniaLSTMDataset(dataset_data, split='val', task=task)
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=lstm_collate_fn,
            num_workers=2
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lstm_collate_fn,
            num_workers=2
        )
        
        # Define loss and optimizer based on task
        if task == 'y_los':  # Regression
            criterion = nn.MSELoss()
            output_activation = None  # Raw output for regression
        else:  # Classification (y_m, y_d)
            criterion = nn.BCEWithLogitsLoss()  # Binary classification
            output_activation = torch.sigmoid

    def encode_static_feats(self, raw_static_feats):
        """
        Process static features by normalizing continuous features and
        encoding categorical features.

        Args:
            raw_static_feats (np array): Raw static features (rows: episodes,
                columns: features)

        Developer:
            Samer A. Mohamed.
        """

        # Normalize continuous features
        boolean_mask = np.array(list(self._static_feat_names.values()))==False
        if np.any(boolean_mask):
            mean = np.mean(raw_static_feats[:, boolean_mask], axis=0, keepdims=True)
            std = np.std(raw_static_feats[:, boolean_mask], axis=0, keepdims=True)
            raw_static_feats[:, boolean_mask] = \
                (raw_static_feats[:, boolean_mask] - mean) / (std + 1e-8)

        # One-hot encode categorical features
        if not cat_indices:
            return arr.copy()
        
        # Sort indices in descending order for proper deletion
        cat_indices = sorted(cat_indices, reverse=True)
        result = arr.copy()
        
        for col_idx in cat_indices:
            col_data = result[:, col_idx].astype(int)
            
            # Get unique values and sort
            unique_vals = np.sort(np.unique(col_data))
            num_classes = len(unique_vals)
            
            # Create one-hot encoding using advanced indexing
            one_hot = np.zeros((result.shape[0], num_classes))
            
            # Map values to indices (handles non-consecutive values)
            val_to_idx = {val: i for i, val in enumerate(unique_vals)}
            indices = np.array([val_to_idx[val] for val in col_data])
            
            # Set appropriate positions to 1
            one_hot[np.arange(result.shape[0]), indices] = 1
            
            # Remove original column and insert one-hot columns
            result = np.delete(result, col_idx, axis=1)
            result = np.hstack([result[:, :col_idx], 
                                one_hot, 
                                result[:, col_idx:]])

        return raw_static_feats
    
    def generate_checkpoint(self, dataset, task):
        """
        Generate a checkpoint for the model after training.
        
        Args:
            dataset (str): {'MIMIC4', 'CAPAI', etc.}
            task (str): The task the model is trained to execute.

        Developer:
            Samer A. Mohamed.
        """

        # Load your data
        dataset_data = torch.load(os.path.join(self._torch_dataset_dir, dataset + '.pt'))

        # Extract samples/episodes of dynamic features
        sample_dynamic = dataset_data['train']['features']['dynamic']
        
        # Extract desired static features from .pt file
        sample_static = dataset_data['train']['features']['static']
        sample_static = np.column_stack([sample_static[key] for key in list(self._static_feat_names)])

        # Process raw static features from the dataset file
        sample_static = self.encode_static_feats(sample_static)

        # Merge static and dynamic features
        sample_features = self.merge_features(sample_static, sample_dynamic)
        sample_labels

        # Check data dimensions
        input_dim = sample_features[0].shape[1]                                                                     # LSTM input dimension

        # Configuration
        config = {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'batch_size': 64,
            'num_epochs': 10,
            'learning_rate': 0.0001,
            'task': task,  
        }

        # Determine output based on task
        if config['task'] == 'y_los':
            num_classes = 1                                                                                         # Regression output
            task_type = 'regression'
        else:
            num_classes = 1                                                                                         # Binary classification
            task_type = 'prediction'

        # Initialize model
        model = LSTM(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dim=256,
            batch_first=True,
            dropout=0.01,
            layers_num=3,
            task=task_type
        )

        # Train
        print(f"Training LSTM with input_dim={input_dim}, task={config['task']}")
        trained_model, history = train_lstm_model(sample_features, sample_labels, model, config)

        # Save model
        torch.save({
            'model_state_dict': trained_model.state_dict(),
            'config': config,
            'history': history
        }, f'lstm_{task}.pth')
        
        print("Training completed!")

# ==================== USAGE ====================

def main():
    # Paths to your data
    data_dirs = {
        'train': 'data/train_episodes',
        'val': 'data/val_episodes', 
        'test': 'data/test_episodes'
    }
    
    label_files = {
        'mortality': 'labels/mortality.csv',
        'readmission': 'labels/readmission.csv',
        'los': 'labels/length_of_stay.csv'
    }
    
    # STEP 1: Preprocess once (comment out after first run)
    preprocess_to_torch_format(data_dirs, label_files, save_dir='processed')
    
    # STEP 2: Load preprocessed data (fast!)
    train_dataset = PreprocessedDataset('processed/train.pt')
    val_dataset = PreprocessedDataset('processed/val.pt')
    test_dataset = PreprocessedDataset('processed/test.pt')
    
    # Get input dimension from dataset
    input_dim = len(train_dataset.data['feature_cols'])
    num_tasks = train_dataset.data['num_tasks']
    
    print(f"\nDataset Info:")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Input dimension: {input_dim}")
    print(f"Number of tasks: {num_tasks}")
    
    # STEP 3: Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=32, 
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    # STEP 4: Train your LSTM
    for batch in train_loader:
        features = batch['features']  # Ready for LSTM
        lengths = batch['lengths']
        labels = batch['labels']
        
        # Your LSTM code here...
        break  # Just for demo

if __name__ == "__main__":
    main()


def merge_features_gpu(static_dict, dynamic_tensors, device='cuda'):
    """
    GPU-accelerated vectorized merge.
    """
    # Static features on CPU first
    static_matrix = np.column_stack([static_dict[key] for key in sorted(static_dict.keys())])
    static_tensor = torch.from_numpy(static_matrix).float()
    
    # Move to GPU
    static_tensor = static_tensor.to(device)
    
    # Get lengths and prepare dynamic tensors
    episode_lengths = []
    dynamic_on_device = []
    
    for t in dynamic_tensors:
        episode_lengths.append(t.shape[0])
        dynamic_on_device.append(t.to(device))
    
    episode_lengths = torch.tensor(episode_lengths, device=device)
    
    # Vectorized repeat
    static_repeated = torch.repeat_interleave(static_tensor, episode_lengths, dim=0)
    dynamic_stacked = torch.cat(dynamic_on_device, dim=0)
    
    # Merge
    all_features = torch.cat([static_repeated, dynamic_stacked], dim=1)
    
    # Split
    split_indices = torch.cumsum(episode_lengths, dim=0)[:-1]
    return torch.tensor_split(all_features, split_indices.tolist())

def merge_numpy_vectorized(static_dict, dynamic_tensors):
    """
    Pure NumPy vectorized implementation (fastest for CPU).
    """
    # Static features: [num_episodes, static_dim]
    static_matrix = np.column_stack([static_dict[key] for key in sorted(static_dict.keys())])
    
    # Episode lengths
    episode_lengths = [t.shape[0] for t in dynamic_tensors]
    
    # Repeat static features
    static_repeated = np.repeat(static_matrix, episode_lengths, axis=0)
    
    # Convert dynamic tensors to numpy and concatenate
    dynamic_arrays = [t.numpy() if isinstance(t, torch.Tensor) else t for t in dynamic_tensors]
    dynamic_stacked = np.concatenate(dynamic_arrays, axis=0)
    
    # Merge
    all_features = np.concatenate([static_repeated, dynamic_stacked], axis=1)
    
    # Split back
    split_points = np.cumsum([0] + episode_lengths)[:-1]
    split_features = np.split(all_features, split_points[1:])
    
    # Convert to torch tensors
    return [torch.from_numpy(arr) for arr in split_features]
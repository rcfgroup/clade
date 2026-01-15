"""
Developed on Wed December 24 2025

Description:

This code defines pipeline classes for SLAIDER's benchmarking models.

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
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
import numpy as np
from models import LSTM
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error
from collections import defaultdict
import copy


# ==================== POSTPROCESSING ====================

def postprocess_to_torch_format(dataset, save_dir):
    """
    Convert all CSV files to PyTorch tensors for training.
    
    Args:
        dataset (str): {'MIMIC4', 'CAPAI', etc.}
        save_dir (str): Where to save processed tensors.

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
            {
                'dynamic': [], 
                'static': []
            },
            'labels': 
            {
                'mortality': [],
                'deterioration': [],
                'los': []
            }, 
            'metadata': []
        }, 
        'val': 
        {
            'features':
            { 
                'dynamic': [], 
                'static': []
            }
            'labels': 
            {
                'mortality': [],
                'deterioration': [],
                'los': []
            }, 
            'metadata': []
        }, 
        'test': 
        {
            'features': 
            {
                'dynamic': [], 
                'static': []
            },
            'labels': 
            {
                'mortality': [],
                'deterioration': [],
                'los': []
            }, 
            'metadata': []
        }
    }
    splits = list(dataset_data.keys())

    # Processing csv files
    print(f'LOG: processing raw task dataset files into usable torch files...')
    for split in splits:
        # Get unique episodes within the list file
        print(f'LOG: Handling {split} split...')
        list_file = pd.read_csv(os.path.join(save_dir, split + '_listfile.csv'))                                    # Read the list file
        list_file.columns = list_file.columns.str.lower()                                                           # Confirm list file columns are lowercase
        unique_episodes = list_file['episode_file'].unique()                                                        # Unique episodes/stays within file

        # Loop over episodes
        label_list = []
        for episode in unique_episodes:
            # Vital signs/dynamic features
            if split == 'train' or split == 'val':
                dynamic_features_df = pd.read_csv(os.path.join(save_dir, 'train', episode))                         # Read episode vital signs raw file
            else:
                dynamic_features_df = pd.read_csv(os.path.join(save_dir, 'test', episode))                          # Read episode vital signs raw file
                
            # Run only once, since this repeats for each episode
            if split == splits[0] and episode == unique_episodes[0]:
                # Demographic/static features
                static_feature_cols = [feat for feat in list_file.columns if feat not in ['episode_file', 
                    'timer', 'stay_id', 'hadm_id', 'y_m', 'y_d', 'y_los']]                                          # Include static features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable static features: {static_feature_cols}')

                # Construct static data dictionary
                dataset_data['train']['features']['static'] = {key: [] for key in static_feature_cols}
                dataset_data['val']['features']['static'] = dataset_data['train']['features']['static'] 
                dataset_data['test']['features']['static'] = dataset_data['train']['features']['static'] 

                # Labels
                label_cols = ['y_m', 'y_d', 'y_los']                                                                # Include desired tasks that are recognized by the csv file

                # Vital signs
                dynamic_feature_cols = [col for col in dynamic_features_df.columns 
                        if col != 'Hours']                                                                          # Include desired features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable vital signs: {dynamic_feature_cols}')

            # Episode dataframes
            merged_static_label_df_episode = list_file[list_file['episode_file']==episode][['timer'] \
                + static_feature_cols + label_cols]

            # Merge dataframes to maintain order
            merged = pd.merge(dynamic_features_df, merged_static_label_df_episode, left_on='Hours', 
                right_on='timer', how='inner')

            # Add to dictionary
            for key in static_feature_cols:
                dataset_data[split]['features']['static'][key].append(merged[key].values[0])                        # Separate demographic variables for episode
            label_list.append(merged[label_cols])                                                                   # Separate labels for episode 
            dataset_data[split]['features']['dynamic'].append(torch.tensor(merged[dynamic_feature_cols].values,
               dtype=torch.float32))                                                                                # Separate vital signs for episode

    print(f'LOG: dataset saved to: {os.path.join(save_dir, dataset + ".pt")}')
    torch.save(dataset_data, os.path.join(save_dir, dataset + ".pt"))


# ==================== LSTM Pneumonia Pipeline ====================

class PneumoniaLSTM():

    def __init__(self, ds_path, static_feats={'age': False, 'gender': True, 'race': True}):
        """
        Class constructor.
        
        Args:
            ds_path (str): Path to dataset .pt files
            static_feats (dict): Dictionary containing the description of static features
        
        Returns:
            N/A

        Developer:
            Samer A. Mohamed.
        """

        self._torch_dataset_dir = ds_path
        self._static_feat_names = static_feats
        self._max_stay_len = 240

    def train_model(padded_features, lengths_tensor, labels_tensor, model, config):
        """
        Train LSTM model with padded sequences and packed processing.
        
        Args:
            padded_features: Feature tensors [max_duration_length, feature_dim]
            lengths_tensor: Tensor of original sequence lengths before padding
            labels_tensor: Label tensors (per episode)
            model: LSTM model instance
            config: Training configuration dict
        
        Returns:
            trained_model, training_history

        Developer:
            Samer A. Mohamed.
        """

        # Setup device
        device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
        model = model.to(device)
        
        # Move tensors to the device
        labels_tensor = labels_tensor.float().to(device)
        padded_features = padded_features.to(device)
        lengths_tensor = lengths_tensor.to(device)
        
        # Create dataset and dataloader
        dataset = TensorDataset(padded_features, lengths_tensor, labels_tensor)
        batch_size = config.get('batch_size', 32)
        
        train_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Keep 0 for compatibility with packed sequences
        )
        
        # Define loss and optimizer
        task = config.get('task', 'mortality')
        
        if task == 'los':  
            criterion = nn.SmoothL1Loss()                                                                           # Regression with Huber loss
        else:  
            labels_np = labels_tensor.cpu().numpy()  
            w = np.mean(labels_np == 0)                                                                             # w = fraction of negative samples
            pos_weight = torch.tensor([w / (1 - w + 1e-8)]).to(device)                                              # Calculate pos_weight = w / (1-w) for BCEWithLogitsLoss
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)                                                 # Classification (mortality, deterioration)
        
        learning_rate = config.get('learning_rate', 0.001)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5, verbose=True
        )
        
        # Early stopping
        patience = config.get('patience', 10)
        best_val_loss = float('inf')
        epochs_no_improve = 0
        best_model_state = None
        
        # Training history
        history = defaultdict(list)
        
        # Training loop
        num_epochs = config.get('num_epochs', 50)
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_predictions = []
            train_targets = []
            
            for batch_features, batch_lengths, batch_labels in train_loader:
                optimizer.zero_grad()
                
                # Forward pass
                outputs, _ = model(batch_features, batch_lengths.cpu())                                             # lengths must be on CPU for pack_padded_sequence
                
                # Squeeze if needed
                if outputs.dim() > 1 and outputs.shape[1] == 1:
                    outputs = outputs.squeeze(1)
                
                # Calculate loss
                loss = criterion(outputs, batch_labels)
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)                                    # Gradient clipping
                optimizer.step()
                
                # Track metrics
                train_loss += loss.item() * batch_features.size(0)
                
                # Store predictions and targets
                if task == 'los':
                    train_predictions.extend(outputs.detach().cpu().numpy())
                    train_targets.extend(batch_labels.cpu().numpy())
                else:
                    preds = (outputs.detach().cpu().numpy() > 0.5).astype(int)
                    train_predictions.extend(preds)
                    train_targets.extend(batch_labels.cpu().numpy().astype(int))
            
            # Calculate training metrics
            train_loss /= len(dataset)
            history['train_loss'].append(train_loss)
            
            if task == 'los':
                train_mae = mean_absolute_error(train_targets, train_predictions)
                train_rmse = np.sqrt(mean_squared_error(train_targets, train_predictions))
                history['train_mae'].append(train_mae)
                history['train_rmse'].append(train_rmse)
                
                print(f"Epoch {epoch+1}/{num_epochs}: "
                    f"Train Loss: {train_loss:.4f}, "
                    f"MAE: {train_mae:.4f}, RMSE: {train_rmse:.4f}")
            else:
                train_acc = accuracy_score(train_targets, train_predictions)
                history['train_acc'].append(train_acc)
                
                print(f"Epoch {epoch+1}/{num_epochs}: "
                    f"Train Loss: {train_loss:.4f}, "
                    f"Accuracy: {train_acc:.4f}")
            
            # Validation (using same data for simplicity - in real code you'd have separate val set)
            model.eval()
            val_loss = 0.0
            val_predictions = []
            val_targets = []
            
            with torch.no_grad():
                for batch_features, batch_lengths, batch_labels in train_loader:
                    outputs, _ = model(batch_features, batch_lengths.cpu())
                    
                    if outputs.dim() > 1 and outputs.shape[1] == 1:
                        outputs = outputs.squeeze(1)
                    
                    loss = criterion(outputs, batch_labels)
                    val_loss += loss.item() * batch_features.size(0)
                    
                    if task == 'los':
                        val_predictions.extend(outputs.cpu().numpy())
                        val_targets.extend(batch_labels.cpu().numpy())
                    else:
                        preds = (outputs.cpu().numpy() > 0.5).astype(int)
                        val_predictions.extend(preds)
                        val_targets.extend(batch_labels.cpu().numpy().astype(int))
            
            val_loss /= len(dataset)
            history['val_loss'].append(val_loss)
            
            if task == 'los':
                val_mae = mean_absolute_error(val_targets, val_predictions)
                val_rmse = np.sqrt(mean_squared_error(val_targets, val_predictions))
                history['val_mae'].append(val_mae)
                history['val_rmse'].append(val_rmse)
            else:
                val_acc = accuracy_score(val_targets, val_predictions)
                history['val_acc'].append(val_acc)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        # Load best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        return model, dict(history)

    def encode_static_feats(self, raw_static_feats):
        """
        Process static features by normalizing continuous features and
        encoding categorical features.

        Args:
            raw_static_feats (np array): Raw static features (rows: episodes,
                columns: features)

        Returns:
            processed (np array): Encoded normalized static features

        Developer:
            Samer A. Mohamed.
        """

        # Make copy
        processed = raw_static_feats.copy()
        
        # Get boolean masks
        is_categorical = np.array(list(self._static_feat_names.values()))
        cont_mask = ~is_categorical  # Continuous features
        cat_mask = is_categorical    # Categorical features
        
        # 1. Normalize continuous features (in-place, keeps position)
        if np.any(cont_mask):
            cont_features = processed[:, cont_mask]
            mean = np.mean(cont_features, axis=0, keepdims=True)
            std = np.std(cont_features, axis=0, keepdims=True)
            processed[:, cont_mask] = (cont_features - mean) / (std + 1e-8)
        
        # 2. One-hot encode categorical features
        if np.any(cat_mask):
            # We'll build the final array while preserving order
            final_parts = []
            
            # Process each column in original order
            for col_idx, is_cat in enumerate(is_categorical):
                if not is_cat:  # Continuous feature
                    # Already normalized, add as is
                    final_parts.append(processed[:, col_idx:col_idx+1])
                else:  # Categorical feature
                    col_data = processed[:, col_idx].astype(int)
                    unique_vals = np.sort(np.unique(col_data))
                    
                    # Create one-hot
                    one_hot = np.zeros((processed.shape[0], len(unique_vals)))
                    val_to_idx = {val: i for i, val in enumerate(unique_vals)}
                    indices = np.array([val_to_idx[val] for val in col_data])
                    one_hot[np.arange(processed.shape[0]), indices] = 1
                    
                    final_parts.append(one_hot)
            
            # Combine all parts in original order
            processed = np.hstack(final_parts)
        
        return processed

    def merge_features_vectorized(self, static_np, dynamic_tensors):
        """
        Pure NumPy vectorized implementation (fastest for CPU).

        Args:
            static_np (np array): Static features (one per episode)
            dynamic_tensors (list): List of dynamic features (varying length per episode)

        Returns:
            Merged list of full feature tensors

        Developer:
            Samer A. Mohamed.
        """
        # Episode lengths
        episode_lengths = [t.shape[0] for t in dynamic_tensors]
        
        # Repeat static features
        static_repeated = np.repeat(static_np, episode_lengths, axis=0)
        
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

    def pad_sequences_pytorch(self, sequences, target_length=None, padding_value=0.0, batch_first=True):
        """
        Pad sequences using PyTorch's built-in function.
        
        Args:
            sequences: List of tensors [L_i, D]
            target_length: If None, pad to max length
            padding_value: Padding value
            batch_first: Return [B, L, D] if True, else [L, B, D]
        
        Returns:
            padded: Padded tensor

        Developer:
            Samer A. Mohamed.
        """

        # Determine target length
        if target_length is None:
            max_len = max(len(seq) for seq in sequences)
            target_length = max_len

        # Truncate sequences longer than target
        if max_len > target_length:
            sequences = [seq[:target_length] for seq in sequences]
        
        # Pad sequences
        padded = pad_sequence(sequences, 
                            batch_first=batch_first, 
                            padding_value=padding_value)
        
        return padded
    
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
        sample_dynamic_torch = dataset_data['train']['features']['dynamic']
        
        # Extract desired static features from .pt file
        sample_static_dict = dataset_data['train']['features']['static']
        sample_static_np = np.column_stack([sample_static_dict[key] for key in list(self._static_feat_names)])

        # Process raw static features from the dataset file into LSTM feature format
        # i.e., normalize continuous variables and one-hot-encode catgorical ones
        sample_static_np = self.encode_static_feats(sample_static_np)

        # Merge static and dynamic features
        sample_features = self.merge_features_vectorized(sample_static_np, sample_dynamic_torch)

        # Limit features to maximum stay length (this was already handled in preprocessing code, but no harm doing it again)
        sample_features = [f[:self._max_stay_len] for f in sample_features]

        # Get original episodes' temporal lengths
        sample_original_lengths = torch.tensor([t.shape[0] for t in sample_features])

        # Pad features to max length for batch processing
        padded_features = torch.stack([
            F.pad(f, (0, 0, 0, self._max_stay_len - len(f)))
            for f in sample_features
        ])

        # Extract task labels
        sample_labels = dataset_data['train']['labels'][task]

        # Check input dimension
        input_dim = self._max_stay_len                                                                              # LSTM input dimension

        # Configuration
        config = {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'batch_size': 64,
            'num_epochs': 50,
            'learning_rate': 0.0001,
            'task': task,  
            'patience': 10
        }

        # Determine output based on task
        if config['task'] == 'los':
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
            dropout=0.5,
            layers_num=3,
            task=task_type
        )

        # Train
        print(f"Training LSTM with input_dim={input_dim}, task={config['task']}")
        trained_model, history = train_model(sample_features, sample_original_lengths, sample_labels, model, config)

        # Save model
        torch.save({
            'model_state_dict': trained_model.state_dict(),
            'config': config,
            'history': history
        }, f'lstm_{task}.pth')
        
        print("Training completed!")
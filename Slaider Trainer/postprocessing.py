"""
Developed on Wed December 24 2025

Description:

This code defines methods for postprocessing/loading EHR data into usable pytorch format for training and testing. 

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

    # Specify dataset directories
    parent_dir = os.path.dirname(os.path.abspath(__file__))                                                         # Up one
    grandparent_dir = os.path.dirname(parent_dir)                                                                   # Up two
    dsDirectory = os.path.join(grandparent_dir, 'Slaider Preprocessor', 
        'Task Datasets', dataset)
    os.makedirs(save_dir, exist_ok=True)
    
    # Access split list files
    splits = ['train', 'val', 'test']
    dataset_data = {}
    for split in splits:
        # Get unique episodes within the list file
        list_file = pd.read_csv(os.path.join(dsDirectory, split + '_listfile.csv'))                                 # Read the list file
        unique_episodes = list_file['episode_file'].unique()                                                        # Unique episodes/stays within file

        # Loop over episodes
        dynamic_features_list = []
        static_features_list = []
        label_list = []
        for episode in unique_episodes:
            # Vital signs/dynamic features
            if split == 'train' or split == 'valid':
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
                        if re.sub(r'[_0-9]', '', col) in dynamic_feats]                                             # Include desired features that are recognized by the csv file
                print(f'LOG: utilizing the following acceptable vital signs: {dynamic_feature_cols}')

            # Episode dataframes
            static_df_episode = list_file[list_file['episode_file']==episode]['timer' \
                + static_feature_cols]
            dynamic_df_episode = dynamic_features_df['Hours' + dynamic_feature_cols]
            label_df_episode = list_file[list_file['episode_file']==episode]['timer' \
                + label_cols]

            # Merge dataframes to maintain order
            merged = pd.merge(static_df_episode, label_df_episode, left_on='timer', right_on='timer', 
                how='inner')
            merged = pd.merge(dynamic_df_episode, merged, left_on='Hours', right_on='timer', 
                how='inner')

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
            static_df_split[['age', 'income', 'height']] = static_df_split[['age', 'income', 'height']].apply(
                lambda col: (col - col.mean()) / col.std()
            )
        if ENCODE_STAT:
            static_df_split = pd.get_dummies(static_df_split, columns=['color', 'size'])

        # Save split data
        labels_dict = {}
        for task in label_cols:
            labels_dict[task] = label_df_split[task]
        
        dataset_data[split] = {
            # Feature families
            'features': {
                'static': static_df_split,
                'dynamic': dynamic_df_split
            },
            
            # Labels for different tasks
            'labels': labels_dict
        }

    torch.save(dataset_data, os.path.join(save_dir, dataset + '.pt'))

        
            
    print("Loading labels...")
    subsets = ['train', 'test']
    label_dict = {}
    for task, file_path in label_files.items():
        df = pd.read_csv(file_path)
        # Find episode ID column
        id_col = [c for c in df.columns if 'id' in c.lower() or 'episode' in c.lower()][0]
        # Find label column
        label_col = task if task in df.columns else df.columns[1]
        
        label_dict[task] = {
            str(row[id_col]): float(row[label_col])
            for _, row in df.iterrows()
        }
    
    # 2. Get common feature columns (check first file from each split)
    feature_cols = None
    for split_dir in data_dirs.values():
        files = sorted(glob.glob(f"{split_dir}/*.csv"))
        if files:
            df = pd.read_csv(files[0])
            cols = [c for c in df.columns if 'time' not in c and 'id' not in c]
            if feature_cols is None:
                feature_cols = set(cols)
            else:
                feature_cols = feature_cols.intersection(set(cols))
    
    feature_cols = list(feature_cols)
    print(f"Found {len(feature_cols)} common features")
    
    # 3. Process each split
    for split_name, data_dir in data_dirs.items():
        print(f"\nProcessing {split_name} split...")
        files = sorted(glob.glob(f"{data_dir}/*.csv"))
        
        features_list = []
        lengths_list = []
        labels_list = []
        
        for i, file_path in enumerate(files):
            if i % 100 == 0:
                print(f"  Processed {i}/{len(files)} files")
            
            # Get episode ID
            episode_id = Path(file_path).stem
            
            # Skip if no labels
            if not all(episode_id in label_dict[t] for t in label_dict):
                continue
            
            # Load CSV
            df = pd.read_csv(file_path)
            
            # Convert features to tensor
            features = torch.FloatTensor(df[feature_cols].values)  # [seq_len, features]
            
            # Get labels tensor
            labels = torch.FloatTensor([
                label_dict[task][episode_id] for task in label_dict
            ])  # [num_tasks]
            
            features_list.append(features)
            lengths_list.append(len(features))
            labels_list.append(labels)
        
        # Save this split
        torch.save({
            'features': features_list,    # List of tensors
            'lengths': torch.LongTensor(lengths_list),
            'labels': torch.stack(labels_list),
            'feature_cols': feature_cols,
            'num_tasks': len(label_dict)
        }, f"{save_dir}/{split_name}.pt")
        
        print(f"  Saved {len(features_list)} episodes to {save_dir}/{split_name}.pt")
    
    print(f"\nPreprocessing complete! Data saved in '{save_dir}/'")

# ==================== LOAD PREPROCESSED DATA ====================

class PreprocessedDataset(torch.utils.data.Dataset):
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
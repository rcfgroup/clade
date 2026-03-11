"""
Developed on Tue December 23 2025

Description:

This code defines classes for LSTM model training and checkpoint generation for pneumonia prognostic tasks.  

@developer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader 
import os  
import sys  

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from util import one_hot_encode, normalize

# ==================== LSTM classes ====================

class LSTM(nn.Module):
    """
    This class inherits from the original nn.Module class. It is used 
    to provide methods for LSTM creation, weight initialization and
    forward propagation.

    Attributes:
        hidden_dim (int): dimension of hidden units.
        layers_num (int): number of LSTM layers.
        task (str): the prognostic task (e.g., los, mortality, deterioration).
        do (float): dropout hyperparameter to reduce overfitting.
        feats_dim (int): the size of the output representation from the LSTM backbone (LSTM final hidden state).
        dense_layer (torch.Tensor): the fully-connected layer that processes backbone representation into useful outputs.

    Reviewer:
        Samer A. Mohamed.
    """
    def __init__(self, input_dim=26, num_classes=1, hidden_dim=128, batch_first=True, dropout=0.0, layers_num=1, task='mortality'):
        """
        Class constructor: initializes class parameters.
    
        Args:
            input_dim (int): size of input raw features (from the records).
            num_classes (int): number of output classes from the fully connected layer.
            hidden_dim (int): dimension of hidden units.
            batch_first (bool): whether or not you want the batch size to be the first dimension of the tensor.
            dropout (float): dropout magnitude (hyperparameter).
            layers_num (int): number of LSTM layers.
            task (str): the prognostic task (e.g., in-hospital-mortality).
    
        Returns:
            N/A.

        Raises:
            N/A.
    
        Reviewer:
            Samer A. Mohamed.
        """
        # Initialize and define network hyperparameters
        super().__init__()                                    # Call the constructor of the parent class nn.Module
        self.hidden_dim = hidden_dim
        self.layers_num = layers_num
        self.task = task
        self.feats_dim = hidden_dim                           # Size of the output features from the LSTM backbone (LSTM final hidden state)

        # Create the backbone
        for layer in range(layers_num):
            # Loop to create sequence of layers
            setattr(self, f'layer{layer}', nn.LSTM(
                input_dim, hidden_dim,
                batch_first=batch_first,
                dropout = dropout)
            )
            # The input dimension of layer k+1 is the hidden state dimension of layer k
            input_dim = hidden_dim 

        # Add dropout utility (if dropout parameter > 0.0)
        self.do = None
        if dropout > 0.0:
            self.do = nn.Dropout(dropout) # Dropout

        # Create the feature processing fully connected layer
        self.dense_layer = nn.Linear(hidden_dim, num_classes)

        # Initialize network weights by calling the weight initialization function
        self.initialize_weights()

    def initialize_weights(self):
        """
        Weight initialization function: initializes network weights.
    
        Args:
            N/A.
    
        Returns:
            N/A.

        Raises:
            N/A.
    
        Reviewer:
            Samer A. Mohamed.
        """
        for model in self.modules():
            # Iterate through the individual layers/modules/models in your class
            if type(model) in [nn.Linear]:
                # Output generator FC layer/network weight initialization
                nn.init.xavier_uniform_(model.weight) # Xavier/Glorot uniform initialization for FC layer weights
                nn.init.zeros_(model.bias)            # Zeros for bias 
            elif type(model) in [nn.LSTM, nn.RNN, nn.GRU]:
                # Backbone layers/network weight initialization
                for name, param in model.named_parameters():
                    if 'weight_hh' in name:
                        nn.init.orthogonal_(param)          # Hidden-to-hidden weight orthogonal initialization
                    elif 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)      # Input-to-hidden xavier uniform initialization
                    elif 'bias' in name:
                        nn.init.zeros_(param)               # Bias, all zeros

    def forward(self, x, seq_lengths):
        """
        Forward prop function: propagates raw input through the network.
    
        Args:
            x (torch.Tensor): raw input features from health records.
            seq_lengths (list): list of the original lengths of each input sequence (health records vary in 
                temporal length based on length of stay, mortality, etc).
    
        Returns:
            out (torch.Tensor): class prediction scores/regression outputs, depending on task.
            feats (torch.Tensor): processed feature output from the LSTM backbone.

        Raises:
            N/A.
    
        Reviewer:
            Samer A. Mohamed.
        """
        # Apply packing to original padded features to avoid processing pads needlessly + avoid sorting
        x = torch.nn.utils.rnn.pack_padded_sequence(x, seq_lengths, batch_first=True, enforce_sorted=False)

        # Propagate raw features through the LSTM backbone to produce processed features
        for layer in range(self.layers_num):
            # Get the full list of temporal outputs (x) and the final output (ht) from k-th layer
            x, (ht, _) = getattr(self, f'layer{layer}')(x) # Output of k-th layer becomes input of (k+1)-th layer
        feats = ht[-1] # Squeeze the first unnecessary dimension (3D to 2D)

        # Implement dropout (if present)
        if self.do is not None:
            feats = self.do(feats) # Final processed features

        # The final network output from the FC layer after processed features are further processed into outputs
        out = self.dense_layer(feats)

        # Add non-linear activation (Sigmoid) for classification, otherwise raw output is used for regression
        if self.task == 'mortality' or self.task == 'deterioration':
            out = torch.sigmoid(out) # Add sigmoid for mortality probability, but use raw output for regression (i.e., length of stay)
        
        return out, feats


class LSTM_Dataset(Dataset):
    """
    This class inherits from the original utils.data class. 
    
    It is used to reshape the standard data from the .pt file into the LSTM's input/output format.

    Attributes:
        episode_order_per_sample (torch.Tensor): 1D tensor representing episode order per time sample (no. of time samples, ).
        dynamic_feats_per_sample (torch.Tensor): 2D tensor of size (no. of time samples, no. of vital signs).
        static_feats_per_stay (torch.Tensor): 2D tensor of size (no. of episodes, no. of static features)
        labels_per_sample (torch.Tensor): 1D tensor of size (no. of time samples, ).
        max_seq_length (int): Maximum temporal sequence size for the LSTM.
        episode_starts (torch.Tensor): Pre-computed episode start indices for O(1) lookup

    Developer:
        Samer A. Mohamed.
    """
    def __init__(self, episode_order_per_sample, dynamic_feats_per_sample, static_feats_per_stay, labels_per_sample, max_seq_length):
        """
        Initialize dataset function: initializes the dataset that the model is going to use.
    
        Args:
            episode_order_per_sample (torch.Tensor): 1D integer tensor representing episode id per time sample (no. of time samples, ).
            dynamic_feats_per_sample (torch.Tensor): 2D float tensor of size (no. of time samples, no. of vital signs).
            static_feats_per_stay (torch.Tensor): 2D float tensor of size (no. of episodes, no. of static features)
            labels_per_sample (torch.Tensor): 1D float tensor of size (no. of time samples, ).
            max_seq_length (int): Maximum temporal sequence size for the LSTM.
    
        Returns:
            N/A.

        Raises:
            N/A.
    
        Developer:
            Samer A. Mohamed.
        """
        self.episode_order_per_sample = episode_order_per_sample
        self.dynamic_feats_per_sample = dynamic_feats_per_sample
        self.static_feats_per_stay = static_feats_per_stay
        self.labels_per_sample = labels_per_sample
        self.max_seq_length = max_seq_length
        self.episode_starts = self._compute_episode_starts()
    
    def _compute_episode_starts(self):
        """Find the start index of each episode"""
        # Find where episode order changes
        changes = torch.where(self.episode_order_per_sample[:-1] != self.episode_order_per_sample[1:])[0] + 1
        
        # Start indices for each episode
        starts = torch.cat([torch.tensor([0]), changes])
        
        # Create array where index = episode_order, value = start index
        # Since episode_order goes 0,1,2,..., we can use it directly as index
        num_episodes = len(self.static_feats_per_stay)
        episode_starts = torch.zeros(num_episodes, dtype=torch.long)
        
        for ep_order in range(num_episodes):
            if ep_order < len(starts):
                episode_starts[ep_order] = starts[ep_order]
            else:
                # Handle case where some episodes might be missing? (shouldn't happen)
                episode_starts[ep_order] = len(self.labels_per_sample)
        
        return episode_starts
    
    def __len__(self):
        """Return the total size of the dataset"""
        return len(self.labels_per_sample)
    
    def __getitem__(self, idx):
        """
        Return ONE sample from the dataset at index 'idx'

        Args:
            idx (int): Index of the sequence to be fed to the lstm or grouped within a batch.
        
        Returns:
            tuple (sample, label) 

        Developer:
            Samer A. Mohamed.
        """
        # Get episode order for this sample
        ep_order = self.episode_order_per_sample[idx].item()
        
        # Get episode start using pre-computed array (O(1)!)
        episode_start = self.episode_starts[ep_order]
        
        # Extract dynamic sequence from episode start to current index
        dynamic_seq = self.dynamic_feats_per_sample[episode_start:idx+1]
        
        # Get static features for this episode (ep_order is the correct index!)
        static_feat = self.static_feats_per_stay[ep_order]  # [D_static]
        
        # Replicate static features for each timepoint
        static_seq = static_feat.unsqueeze(0).repeat(len(dynamic_seq), 1)  # [seq_len, D_static]
        
        # Concatenate static and dynamic features
        sample = torch.cat([static_seq, dynamic_seq], dim=1)  # [seq_len, D_static + D_dyn]
        
        # Pad to max_seq_length
        original_length = len(sample)
        if original_length < self.max_seq_length:
            pad_size = self.max_seq_length - len(sample)
            padding = torch.zeros(pad_size, sample.shape[1], dtype=sample.dtype)
            sample = torch.cat([sample, padding], dim=0)
        
        return {
            'sequence': sample, 
            'label': self.labels_per_sample[idx], 
            'actual_length': original_length
        }

# ==================== LSTM utility functions ====================

def lstm_collate(batch):
    """
    Collate function: helper function used by the data loader of the LSTM.

    Returns:
        sequences (torch.Tensor): 3D tensor representing batch of sequences to feed to the LSTM.
        lengths (torch.Tensor): 1D tensor of original sequence lengths before padding.
        labels (torch.Tensor): 1D tensor of sequence labels for the batch.

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """
    # Stack sequences (they're already padded to max_len)
    sequences = torch.stack([item['sequence'] for item in batch])  # [B, max_len, D_dyn]
    lengths = torch.tensor([item['actual_length'] for item in batch])  # [B]
    labels = torch.tensor([item['label'] for item in batch])
    
    return {
        'sequences': sequences,
        'lengths': lengths,
        'labels': labels
    }

def postprocess_features(feat_dict, description):
    """
    Feature postprocessing function: extracts standardized feature tensors from original dataset dictionary.

    Args:
        feat_dict (dict): Feature dictionary.
        description (dict): Dictionary containing feature description.

    Returns:
        postprocessed_tensor (torch.Tensor): postprocessed feature tensor.

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """

    # Prepare features
    processed_features = []
    for key, desc in description.items():
        feat = feat_dict[key]
        
        if desc['is_categorical']:
            proc = one_hot_encode(feat, desc['categ_min'], desc['categ_max'])  # (N, C)                                                    # One-hot encoding 
        else:
            norm_feat, _, _ = normalize(feat)
            proc = norm_feat.unsqueeze(1)                                                                                                  # Normalization
        
        processed_features.append(proc)                                                                                                    # Grouping

    postprocessed_tensor = torch.cat(processed_features, dim=1)                                                                            # Concatenate along feature dimension

    return postprocessed_tensor

def train_model(dataset_path, task, feat_collection, max_seq_length):
    """
    Training function: train model on torch dataset.

    Args:
        dataset_path (string): Dataset path.
        task (string): Prognostic task name.
        feat_collection (dict): Dictionary containing feature names and affiliations.
        max_seq_length (int): Maximum length of LSTM sequence.

    Returns:
        model (torch object): Trained model.

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """

    # Load data
    dataset_data = torch.load(dataset_path)

    # Construct feature descriptions
    dynamic_feat_description = {
        feature: dataset_data['metadata']['dynamic_features']['info'][feature]
        for feature in feat_collection['dynamic']
    }
    static_feat_description = {key: {} for key in feat_collection['static']}
    for key_static in feat_collection['static']:
        if key_static in dataset_data['stats']['categorical static']:
            static_feat_description[key_static]['is_categorical'] = True
            static_feat_description[key_static]['categ_min'] = 0
            static_feat_description[key_static]['categ_max'] = len(dataset_data['stats']['categorical static'][key_static]['count'].keys())-1
        else:
            static_feat_description[key_static]['is_categorical'] = False
    
    # Prepare features (extraction, one-hot encoding, normalization, and grouping)
    static_features_per_stay_train = postprocess_features(dataset_data['features']['static'], 
        static_feat_description)             
    dynamic_features_per_sample_train = postprocess_features(dataset_data['features']['dynamic'], 
        dynamic_feat_description)
    if task == 'mortality':
        key = 'y_m'
    elif task == 'deterioration':
        key = 'y_d'
    elif task == 'los':
        key = 'y_los'
    labels_per_sample_train = dataset_data['labels'][key]
    
    # Create dataset objects
    train_dataset = LSTM_Dataset(
        episode_order_per_sample=dataset_data['episode_order'],
        dynamic_feats_per_sample=dynamic_features_per_sample_train, 
        static_feats_per_stay=static_features_per_stay_train,
        labels_per_sample=labels_per_sample_train,
        max_seq_length=max_seq_length
    )
    
    # Create dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        collate_fn=lstm_collate,
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize model
    D_static = static_features_per_stay_train.shape[1]
    D_dyn = dynamic_features_per_sample_train.shape[1]
    
    model = LSTM(
        input_dim=D_static+D_dyn,
        hidden_dim=256,
        batch_first=True,
        num_classes=1,
        layers_num=3,
        dropout=0.5,
        task=task
    )
    
    # Training setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    if task == 'los':
        criterion = nn.SmoothL1Loss()
    else:
        # Handle class imbalance
        pos_weight = ((labels_per_sample_train == 0).sum() / (labels_per_sample_train == 1).sum())
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # Pass as tensor, not float
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    model.train()
    for epoch in range(50):
        total_loss = 0
        for batch in train_loader:
            # Move to device
            sequences = batch['sequences'].to(device)
            lengths = batch['lengths']
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs, _ = model(sequences, lengths)
            
            # Calculate loss
            if task != 'los':
                outputs = outputs.squeeze(1)  # (batch_size, 1) → (batch_size,)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
    
    return model

def generate_checkpoint(dataset_path, task, feat_collection, max_seq_length):
    """
    Checkpoint generation function.

    Args:
        dataset_path (string): Dataset path.
        task (string): Prognostic task name.
        feat_collection (dict): Dictionary containing feature collection.
        max_seq_length (int): Maximum sequence size (maximum stay length in hours).

    Returns:
        N/A.

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """
    # Train model
    trained_model = train_model(dataset_path, task, feat_collection, max_seq_length)
    
    # Save model
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'config': {
            'task': task
        }
    }, f'lstm_{task}.pth')
    
    print("Training completed!")
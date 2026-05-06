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
import copy
from sklearn.metrics import confusion_matrix
import random

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from util import one_hot_encode, normalize, find_optimal_tau

# ==================== LSTM classes ====================

class LSTM(nn.Module):
    """
    This class inherits from the original nn.Module class. It is used to provide methods for LSTM creation, weight initialization and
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
        self.lstm = nn.LSTM(
            input_dim, 
            hidden_dim,
            num_layers=layers_num,
            batch_first=batch_first,
            dropout=dropout if layers_num > 1 else 0  # Only apply dropout if >1 layer
        )

        # Add dropout utility (if dropout parameter > 0.0)
        self.do = nn.Dropout(dropout) if dropout > 0.0 else None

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
        x, (ht, _) = self.lstm(x)  # One call processes all layers
        feats = ht[-1] # Squeeze the first unnecessary dimension (3D to 2D)

        # Implement dropout (if present)
        if self.do is not None:
            feats = self.do(feats) # Final processed features

        # The final network output from the FC layer after processed features are further processed into outputs
        out = self.dense_layer(feats)

        # This part is commented because BCElogits loss us used during training
        # Therefore this part can only be uncommented during inference in Slaider Evaluator
        """
        # Add non-linear activation (Sigmoid) for classification, otherwise raw output is used for regression
        #if self.task == 'mortality' or self.task == 'deterioration' or self.task == 'cardiac arrest':
        #    out = torch.sigmoid(out) # Add sigmoid for mortality probability, but use raw output for regression (i.e., length of stay)
        """
        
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
        mode (str): Dataset construction mode.

    Developer:
        Samer A. Mohamed.
    """
    def __init__(self, episode_order_per_sample, dynamic_feats_per_sample, static_feats_per_stay, labels_per_sample, max_seq_length, mode='per_sample'):
        """
        Initialize dataset function: initializes the dataset that the model is going to use.
    
        Args:
            episode_order_per_sample (torch.Tensor): 1D integer tensor representing episode id per time sample (no. of time samples, ).
            dynamic_feats_per_sample (torch.Tensor): 2D float tensor of size (no. of time samples, no. of vital signs).
            static_feats_per_stay (torch.Tensor): 2D float tensor of size (no. of episodes, no. of static features)
            labels_per_sample (torch.Tensor): 1D float tensor of size (no. of time samples, ).
            max_seq_length (int): Maximum temporal sequence size for the LSTM.
            mode (str): Dataset construction mode.
    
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
        self.mode = mode
    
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
        if self.mode == 'per_sample':
            return len(self.labels_per_sample)
        else:
            return len(self.static_feats_per_stay)
    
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
        if self.mode == 'per_sample':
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
            elif original_length > self.max_seq_length:
                raise ValueError(
                    f"Episode {ep_order} has length {original_length} which exceeds max_seq_length={self.max_seq_length}. "
                    f"Please check your preprocessed dataset or increase max_seq_length."
                )

            return {
            'sequence': sample, 
            'label': self.labels_per_sample[idx], 
            'actual_length': original_length
            }
        else:
            # Extract dynamic sequence from episode start to current index
            dynamic_seq = self.dynamic_feats_per_sample[self.episode_order_per_sample==idx]
            
            # Get static features for this episode (ep_order is the correct index!)
            static_feat = self.static_feats_per_stay[idx]  # [D_static]
            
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
            elif original_length > self.max_seq_length:
                raise ValueError(
                    f"Episode {idx} has length {original_length} which exceeds max_seq_length={self.max_seq_length}. "
                    f"Please check your preprocessed dataset or increase max_seq_length."
                )

            return {
            'sequence': sample, 
            'label': self.labels_per_sample[self.episode_order_per_sample==idx][-1], 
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
    sequences = torch.stack([item['sequence'] for item in batch])  # [B, max_len, D_static + D_dyn]
    lengths = torch.tensor([item['actual_length'] for item in batch])  # [B]
    labels = torch.tensor([item['label'] for item in batch])
    
    return {
        'sequences': sequences,
        'lengths': lengths,
        'labels': labels
    }

def lstm_postprocess_features(feat_dict, description):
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
            norm_feat, _, _ = normalize(feat, desc['mean'], desc['sigma'])
            proc = norm_feat.unsqueeze(1)                                                                                                  # Normalization
        
        processed_features.append(proc)                                                                                                    # Grouping

    postprocessed_tensor = torch.cat(processed_features, dim=1)                                                                            # Concatenate along feature dimension

    return postprocessed_tensor

def lstm_util_dataset_make(task, data, meta, train_mode):
    """
    Utility dataset making function: Create an LSTM utility dataset for training/evaluation.

    Args:
        task (string): Prognostic task name.
        data (dict): Torch dataset full preprocessed data.
        meta (dict): Model metadata.

    Returns:
        util_dataset (object): LSTM utility dataset for training/evaluation.
        D_static (int): Dimension of postprocessed static features.
        D_dyn (int): Dimension of postprocessed dynamic features.
        train_mode (str): Training mode (per sample of per episode)

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """

    # Prepare features (extraction, one-hot encoding, normalization, and grouping)
    static_features_per_stay_train = lstm_postprocess_features(data['features']['static'], 
        meta['static_feat_description'])             
    dynamic_features_per_sample_train = lstm_postprocess_features(data['features']['dynamic'], 
        meta['dynamic_feat_description'])
    if task == 'mortality':
        key = 'y_m'
    elif task == 'deterioration':
        key = 'y_d'
    elif task == 'los':
        key = 'y_los'
    labels_per_sample = data['labels'][key]
    
    # Create utility dataset objects fot training or evaluation 
    util_dataset = LSTM_Dataset(
        episode_order_per_sample=data['episode_order'],
        dynamic_feats_per_sample=dynamic_features_per_sample_train, 
        static_feats_per_stay=static_features_per_stay_train,
        labels_per_sample=labels_per_sample,
        max_seq_length=meta['max_seq_length'],
        mode = train_mode
    )

    # Feature dimensions
    D_static = static_features_per_stay_train.shape[1]
    D_dyn = dynamic_features_per_sample_train.shape[1]

    return util_dataset, D_static, D_dyn

def train_model(train_dataset_path, val_dataset_path, task, feat_collection, max_seq_length, train_mode):
    """
    Training function: train model on torch dataset.

    Args:
        train_dataset_path (string): Training dataset path.
        val_dataset_path (string): Validation dataset path.
        task (string): Prognostic task name.
        feat_collection (dict): Dictionary containing feature names and affiliations.
        max_seq_length (int): Maximum length of LSTM sequence.
        train_mode (str): Training mode (per sample or per episode)

    Returns:
        model (torch object): Trained model.

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """

    # Task keys
    if task == 'mortality':
        key = 'y_m'
    elif task == 'deterioration':
        key = 'y_d'
    elif task == 'los':
        key = 'y_los'

    # Load data
    train_dataset_data = torch.load(train_dataset_path)
    labels_per_sample_train = train_dataset_data['labels'][key]
    val_dataset_data = torch.load(val_dataset_path)
    labels_per_sample_val = val_dataset_data['labels'][key]

    # Construct model metadata
    model_meta = {
        'dynamic_feat_description': {
            feature: train_dataset_data['metadata']['dynamic_features']['info'][feature] for feature in feat_collection['dynamic']
            }, 
        'static_feat_description': {
            feature: train_dataset_data['metadata']['static_features']['info'][feature] for feature in feat_collection['static']
            },
        'max_seq_length': max_seq_length,
        'training_set_metadata': train_dataset_data['metadata'],
        'training_set_stats': train_dataset_data['stats']
    }
    
    # Extract utility training dataset
    train_dataset, D_static, D_dyn = lstm_util_dataset_make(task, train_dataset_data, model_meta, train_mode)
    val_dataset, _, _ = lstm_util_dataset_make(task, val_dataset_data, model_meta, train_mode)
    
    # Create training dataloader
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        collate_fn=lstm_collate,
        num_workers=4,
        pin_memory=True
    )

    # Create validation dataloader
    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        collate_fn=lstm_collate,
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize model
    model_meta['input_dim'] = D_static+D_dyn
    model_meta['hidden_dim'] = 256
    model_meta['batch_first'] = True
    model_meta['num_classes'] = 1
    model_meta['layers_num'] = 3
    model_meta['dropout'] = 0.5
    model = LSTM(
        input_dim=model_meta['input_dim'],
        hidden_dim=model_meta['hidden_dim'],
        batch_first=model_meta['batch_first'],
        num_classes=model_meta['num_classes'],
        layers_num=model_meta['layers_num'],
        dropout=model_meta['dropout'],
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
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.01)
    
    # Training loop
    history = {'train_loss': [], 'val_loss': []}
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    best_tau = None
    for epoch in range(50):
        # Training phase
        model.train()
        train_loss = 0
        for batch in train_loader:
            # Move to device
            sequences = batch['sequences'].to(device)
            lengths = batch['lengths']
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs, _ = model(sequences, lengths)
            
            # Calculate loss
            outputs = outputs.squeeze(1)  # (batch_size, 1) → (batch_size,)
            loss = criterion(outputs, labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        all_probs = [] # All validation output probabilities
        all_labels = [] # All validation labels
        with torch.no_grad():  # No gradients needed for validation
            for batch in val_loader:
                sequences = batch['sequences'].to(device)
                lengths = batch['lengths']
                labels = batch['labels'].to(device)
                
                outputs, _ = model(sequences, lengths)
            
                outputs = outputs.squeeze(1)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                if task == 'mortality' or task == 'deterioration':
                    probs = torch.sigmoid(outputs) # Actual probabilities

                    all_probs.append(probs.cpu())
                    all_labels.append(labels.cpu())
        
        avg_val_loss = val_loss / len(val_loader)
        history['val_loss'].append(avg_val_loss)
        
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")

        if task == 'mortality' or task == 'deterioration':
            all_probs = torch.cat(all_probs).numpy().flatten()
            all_labels = torch.cat(all_labels).numpy().flatten()

        # Early stopping check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())  # Copy to memory
            patience_counter = 0

            if task == 'mortality' or task == 'deterioration':
                # Evaluate validation statistics
                tau, youden_max = find_optimal_tau(all_labels, all_probs)
                print(f"Optimal tau: {tau:.4f}, Youden: {youden_max:.4f}")
                binary_preds = (all_probs >= tau).astype(int)
                tn, fp, fn, tp = confusion_matrix(all_labels, binary_preds).ravel()
                sensitivity = tp / (tp + fn)
                specificity = tn / (tn + fp)
                print(f"Sensitivity: {sensitivity:.4f}")
                print(f"Specificity: {specificity:.4f}")
            else:
                tau = None

            best_tau = tau
        else:
            patience_counter += 1
            if patience_counter >= patience and epoch >= 10:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best state into model before returning
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    model_meta['history'] = history
    
    if task != 'los':
        model_meta['tau'] = float(best_tau) # Add threshold to model metadata
    
    return model, model_meta

def generate_checkpoint(train_dataset_path, val_dataset_path, task, feat_collection, max_seq_length, train_mode='per_sample'):
    """
    Checkpoint generation function.

    Args:
        train_dataset_path (string): Training dataset path.
        val_dataset_path (string): Validation dataset path.
        task (string): Prognostic task name.
        feat_collection (dict): Dictionary containing feature collection.
        max_seq_length (int): Maximum sequence size (maximum stay length in hours).
        train_mode (str): Training mode (per sample or per episode)

    Returns:
        N/A.

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """
    # Train model
    trained_model, model_metadata = train_model(train_dataset_path, val_dataset_path, task, feat_collection, max_seq_length, train_mode)

    # Create the model directory (if not already there)
    model_dir = os.path.join(os.path.dirname(__file__), '../../Checkpoints')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)
    
    # Save model
    model_id = random.randint(1, 10000)
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'model_metadata': model_metadata,
        'config': {
            'task': task,
            'mode': train_mode,
            'ID': model_id
        }
    }, os.path.join(model_dir, f'lstm_{task}.pth'))
    
    print("Training completed!")
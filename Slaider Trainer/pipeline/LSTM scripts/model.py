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
    This class inherits from the original nn.Module class. It is used to provide methods for LSTM creation, weight initialization and
    forward propagation.

    Attributes:
        hidden_dim (int): dimension of hidden units.
        layers_num (int): number of LSTM layers.
        do (float): dropout hyperparameter to reduce overfitting.
        feats_dim (int): the size of the output representation from the LSTM backbone (LSTM final hidden state).
        lstm (nn obj): LSTM backbone.
        classifier_mortality (nn obj): Mortality head.
        classifier_deterioration (nn obj): Deterioration head.
        regressor_los (nn obj): Regression head.

    Reviewer:
        Samer A. Mohamed.
    """
    def __init__(self, input_dim=26, hidden_dim=128, batch_first=True, dropout=0.0, layers_num=1):
        """
        Class constructor: initializes class parameters.
    
        Args:
            input_dim (int): size of input raw features (from the records).
            hidden_dim (int): dimension of hidden units.
            batch_first (bool): whether or not you want the batch size to be the first dimension of the tensor.
            dropout (float): dropout magnitude (hyperparameter).
            layers_num (int): number of LSTM layers.
    
        Returns:
            N/A.

        Raises:
            N/A.
    
        Reviewer:
            Samer A. Mohamed.
        """
        # Initialize and define network hyperparameters
        super().__init__()                                    # Call the constructor of the parent class nn.Module
        self.hidden_dim = hidden_dim                          # Size of the output features from the LSTM backbone (LSTM final hidden state)
        self.layers_num = layers_num                          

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

         # --- THREE TASK-SPECIFIC HEADS (CHANGE HERE) ---
        self.classifier_mortality = nn.Linear(hidden_dim, 1)
        self.classifier_deterioration = nn.Linear(hidden_dim, 1)
        self.regressor_los = nn.Linear(hidden_dim, 1)
        # ------------------------------------------------

        # --- ADD THIS: Learnable uncertainty parameters ---
        self.log_sigma_mort = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_det = nn.Parameter(torch.tensor(0.0))
        self.log_sigma_los = nn.Parameter(torch.tensor(2.3))
        # ------------------------------------------------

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
            out_mortality (torch.Tensor): class prediction outputs, mortality.
            out_deterioration (torch.Tensor): class prediction outputs, deterioration.
            out_los (torch.Tensor): class regression outputs, length-of-stay.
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

        # --- THREE OUTPUTS (CHANGE HERE) ---
        out_mortality = self.classifier_mortality(feats)
        out_deterioration = self.classifier_deterioration(feats)
        out_los = self.regressor_los(feats)
        
        return out_mortality, out_deterioration, out_los, feats
        # -----------------------------------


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

class MultiTaskLSTM_Dataset(Dataset):
    """
    Dataset class that returns all three labels for multi-task learning.
    """
    def __init__(self, episode_order_per_sample, dynamic_feats_per_sample, 
                 static_feats_per_stay, labels_mortality, labels_deterioration, 
                 labels_los, max_seq_length):
        
        self.episode_order_per_sample = episode_order_per_sample
        self.dynamic_feats_per_sample = dynamic_feats_per_sample
        self.static_feats_per_stay = static_feats_per_stay
        self.labels_mortality = labels_mortality
        self.labels_deterioration = labels_deterioration
        self.labels_los = labels_los
        self.max_seq_length = max_seq_length
        self.episode_starts = self._compute_episode_starts()
    
    def _compute_episode_starts(self):
        """Same as before"""
        changes = torch.where(self.episode_order_per_sample[:-1] != self.episode_order_per_sample[1:])[0] + 1
        starts = torch.cat([torch.tensor([0]), changes])
        num_episodes = len(self.static_feats_per_stay)
        episode_starts = torch.zeros(num_episodes, dtype=torch.long)
        
        for ep_order in range(num_episodes):
            if ep_order < len(starts):
                episode_starts[ep_order] = starts[ep_order]
            else:
                episode_starts[ep_order] = len(self.labels_mortality)
        
        return episode_starts
    
    def __len__(self):
        return len(self.labels_mortality)
    
    def __getitem__(self, idx):
        ep_order = self.episode_order_per_sample[idx].item()
        episode_start = self.episode_starts[ep_order]
        
        # Extract sequence
        dynamic_seq = self.dynamic_feats_per_sample[episode_start:idx+1]
        static_feat = self.static_feats_per_stay[ep_order]
        static_seq = static_feat.unsqueeze(0).repeat(len(dynamic_seq), 1)
        sample = torch.cat([static_seq, dynamic_seq], dim=1)
        
        original_length = len(sample)
        
        # Pad if needed
        if original_length < self.max_seq_length:
            pad_size = self.max_seq_length - original_length
            padding = torch.zeros(pad_size, sample.shape[1], dtype=sample.dtype)
            sample = torch.cat([sample, padding], dim=0)
        
        # --- RETURN ALL THREE LABELS (CHANGE HERE) ---
        return {
            'sequence': sample,
            'label_mortality': self.labels_mortality[idx],
            'label_deterioration': self.labels_deterioration[idx],
            'label_los': self.labels_los[idx],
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

def multitask_lstm_collate(batch):
    """
    Collate function for multi-task learning.
    """
    sequences = torch.stack([item['sequence'] for item in batch])
    lengths = torch.tensor([item['actual_length'] for item in batch])
    
    # --- STACK ALL THREE LABELS (CHANGE HERE) ---
    labels_mortality = torch.tensor([item['label_mortality'] for item in batch])
    labels_deterioration = torch.tensor([item['label_deterioration'] for item in batch])
    labels_los = torch.tensor([item['label_los'] for item in batch])
    
    return {
        'sequences': sequences,
        'lengths': lengths,
        'labels_mortality': labels_mortality,
        'labels_deterioration': labels_deterioration,
        'labels_los': labels_los
    }

def multitask_loss(outputs, labels, model, criterion_class, criterion_reg):
    """
    Uncertainty-weighted loss for multi-task learning.
    """
    out_mortality, out_deterioration, out_los = outputs
    labels_mortality, labels_deterioration, labels_los = labels
    
    # Squeeze outputs for loss calculation
    out_mortality = out_mortality.squeeze(1)
    out_deterioration = out_deterioration.squeeze(1)
    out_los = out_los.squeeze(1)
    
    # Calculate individual losses
    loss_mortality = criterion_class(out_mortality, labels_mortality)
    loss_deterioration = criterion_class(out_deterioration, labels_deterioration)
    loss_los = criterion_reg(out_los, labels_los)
    
    # --- CHANGE THIS: Uncertainty weighting ---
    # Precision = exp(-log_sigma)
    total_loss = (torch.exp(-model.log_sigma_mort) * loss_mortality + model.log_sigma_mort +
                  torch.exp(-model.log_sigma_det) * loss_deterioration + model.log_sigma_det +
                  torch.exp(-model.log_sigma_los) * loss_los + model.log_sigma_los)
    # -----------------------------------------
    
    losses_dict = {
        'mortality': loss_mortality.item(),
        'deterioration': loss_deterioration.item(),
        'los': loss_los.item(),
        'total': total_loss.item()
    }
    
    return total_loss, losses_dict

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
            norm_feat, _, _ = normalize(feat, desc['mean'], desc['sigma'])
            proc = norm_feat.unsqueeze(1)                                                                                                  # Normalization
        
        processed_features.append(proc)                                                                                                    # Grouping

    postprocessed_tensor = torch.cat(processed_features, dim=1)                                                                            # Concatenate along feature dimension

    return postprocessed_tensor

def util_dataset_make(data, meta):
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

    Raises:
        N/A.

    Developer:
        Samer A. Mohamed.
    """

    # Prepare features (extraction, one-hot encoding, normalization, and grouping)
    static_features_per_stay = postprocess_features(data['features']['static'], 
        meta['static_feat_description'])             
    dynamic_features_per_sample = postprocess_features(data['features']['dynamic'], 
        meta['dynamic_feat_description'])
    
    # --- GET ALL THREE LABELS (CHANGE HERE) ---
    labels_mortality = data['labels']['y_m']
    labels_deterioration = data['labels']['y_d']
    labels_los = data['labels']['y_los']
    # -------------------------------------------
    
    # Create dataset that returns all three labels
    util_dataset = MultiTaskLSTM_Dataset(  # We'll create this next
        episode_order_per_sample=data['episode_order'],
        dynamic_feats_per_sample=dynamic_features_per_sample, 
        static_feats_per_stay=static_features_per_stay,
        labels_mortality=labels_mortality,
        labels_deterioration=labels_deterioration,
        labels_los=labels_los,
        max_seq_length=meta['max_seq_length']
    )

    # Feature dimensions
    D_static = static_features_per_stay.shape[1]
    D_dyn = dynamic_features_per_sample.shape[1]

    return util_dataset, D_static, D_dyn, labels_mortality, labels_deterioration, labels_los

def train_model(train_dataset_path, val_dataset_path, feat_collection, max_seq_length):
    """
    Multi-task training for mortality, deterioration, and LOS.
    """
    # Load data
    train_dataset_data = torch.load(train_dataset_path)
    val_dataset_data = torch.load(val_dataset_path)
    
    # Construct model metadata (same as before)
    model_meta = {
        'dynamic_feat_description': {
            feature: train_dataset_data['metadata']['dynamic_features']['info'][feature] 
            for feature in feat_collection['dynamic']
        }, 
        'static_feat_description': {
            feature: train_dataset_data['metadata']['static_features']['info'][feature] 
            for feature in feat_collection['static']
        },
        'max_seq_length': max_seq_length,
        'training_set_metadata': train_dataset_data['metadata'],
        'training_set_stats': train_dataset_data['stats']
    }
    
    # Create datasets (using new multi-task version)
    train_dataset, D_static, D_dyn, train_labels_mort, train_labels_det, train_labels_los = util_dataset_make(
        train_dataset_data, model_meta
    )
    val_dataset, _, _, _, _, _ = util_dataset_make(val_dataset_data, model_meta)
    
    # Create dataloaders with new collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
        collate_fn=multitask_lstm_collate,  # ← NEW collate
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        collate_fn=multitask_lstm_collate,  # ← NEW collate
        num_workers=4,
        pin_memory=True
    )
    
    # Initialize multi-task model (no task parameter needed)
    model = LSTM(
        input_dim=D_static+D_dyn,
        hidden_dim=256,
        batch_first=True,
        layers_num=3,
        dropout=0.5
    )
    
    # Training setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # --- LOSS FUNCTIONS (CHANGE HERE) ---
    # Classification loss (with class imbalance for mortality/deterioration)
    pos_weight_mort = ((train_labels_mort == 0).sum() / (train_labels_mort == 1).sum())
    pos_weight_det = ((train_labels_det == 0).sum() / (train_labels_det == 1).sum())
    
    criterion_mortality = nn.BCEWithLogitsLoss(pos_weight=pos_weight_mort)
    criterion_deterioration = nn.BCEWithLogitsLoss(pos_weight=pos_weight_det)
    criterion_los = nn.SmoothL1Loss()  # For regression
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    history = {'train_loss': [], 'val_loss': [], 
               'train_mort': [], 'train_det': [], 'train_los': [],
               'val_mort': [], 'val_det': [], 'val_los': []}
    
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    for epoch in range(50):
        # Training phase
        model.train()
        train_loss_total = 0
        train_losses = {'mortality': 0, 'deterioration': 0, 'los': 0}
        
        for batch in train_loader:
            # Move to device
            sequences = batch['sequences'].to(device)
            lengths = batch['lengths']
            labels_mort = batch['labels_mortality'].to(device)
            labels_det = batch['labels_deterioration'].to(device)
            labels_los = batch['labels_los'].to(device)
            
            # Forward pass
            out_mort, out_det, out_los, _ = model(sequences, lengths)
            
            # Calculate multi-task loss
            outputs = (out_mort, out_det, out_los)
            labels = (labels_mort, labels_det, labels_los)
            loss, losses_dict = multitask_loss(
                outputs, labels, 
                model,  # ← ADD model parameter
                criterion_mortality, criterion_los
            )
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss_total += loss.item()
            train_losses['mortality'] += losses_dict['mortality']
            train_losses['deterioration'] += losses_dict['deterioration']
            train_losses['los'] += losses_dict['los']
        
        # Average training losses
        avg_train_loss = train_loss_total / len(train_loader)
        history['train_loss'].append(avg_train_loss)
        history['train_mort'].append(train_losses['mortality'] / len(train_loader))
        history['train_det'].append(train_losses['deterioration'] / len(train_loader))
        history['train_los'].append(train_losses['los'] / len(train_loader))
        
        # Validation phase
        model.eval()
        val_loss_total = 0
        val_losses = {'mortality': 0, 'deterioration': 0, 'los': 0}
        
        with torch.no_grad():
            for batch in val_loader:
                sequences = batch['sequences'].to(device)
                lengths = batch['lengths']
                labels_mort = batch['labels_mortality'].to(device)
                labels_det = batch['labels_deterioration'].to(device)
                labels_los = batch['labels_los'].to(device)
                
                out_mort, out_det, out_los, _ = model(sequences, lengths)
                
                outputs = (out_mort, out_det, out_los)
                labels = (labels_mort, labels_det, labels_los)
                loss, losses_dict = multitask_loss(
                    outputs, labels, 
                    model,  # ← ADD model parameter
                    criterion_mortality, criterion_los
                )
                
                val_loss_total += loss.item()
                val_losses['mortality'] += losses_dict['mortality']
                val_losses['deterioration'] += losses_dict['deterioration']
                val_losses['los'] += losses_dict['los']
        
        avg_val_loss = val_loss_total / len(val_loader)
        history['val_loss'].append(avg_val_loss)
        history['val_mort'].append(val_losses['mortality'] / len(val_loader))
        history['val_det'].append(val_losses['deterioration'] / len(val_loader))
        history['val_los'].append(val_losses['los'] / len(val_loader))
        
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train Loss: {avg_train_loss:.4f} (M:{history['train_mort'][-1]:.4f}, "
              f"D:{history['train_det'][-1]:.4f}, L:{history['train_los'][-1]:.4f})")
        print(f"  Val Loss:   {avg_val_loss:.4f} (M:{history['val_mort'][-1]:.4f}, "
              f"D:{history['val_det'][-1]:.4f}, L:{history['val_los'][-1]:.4f})")

        # After each epoch, display uncertainty parameters:
        print(f"  Uncertainty params - Mort: {torch.exp(-model.log_sigma_mort).item():.3f}, "
            f"Det: {torch.exp(-model.log_sigma_det).item():.3f}, "
            f"LOS: {torch.exp(-model.log_sigma_los).item():.3f}")
        
        # Early stopping (using total validation loss)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    model_meta['history'] = history
    
    return model, model_meta

def generate_checkpoint(train_dataset_path, val_dataset_path, feat_collection, max_seq_length):
    """
    Generate checkpoint for multi-task model.
    """
    # Train multi-task model (no task parameter needed)
    trained_model, model_metadata = train_model(
        train_dataset_path, val_dataset_path, feat_collection, max_seq_length
    )
    
    # Create model directory
    model_dir = os.path.join(os.path.dirname(__file__), '../../Checkpoints')
    os.makedirs(model_dir, exist_ok=True)
    
    # Save model (now multi-task)
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'model_metadata': model_metadata,
        'config': {
            'tasks': ['mortality', 'deterioration', 'los']  # Now multiple tasks
        }
    }, os.path.join(model_dir, 'lstm_multitask.pth'))
    
    print("Multi-task training completed!")
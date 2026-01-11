"""
Developed on Tue December 23 2025

Description:

This code defines a class for contructing an LSTM that handles electronic health records' sequential/temporal data. 

Furthermore, it defines methods to propagate the input features through the LSTM to yield an output as well as dataset extraction utilities. 

@developer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM(nn.Module):
    """
    This class inherits from the original nn.Module class. It is used 
    to provide methods for LSTM creation, weight initialization and
    forward propagation.

    Attributes:
        hidden_dim (int): dimension of hidden units.
        layers_num (int): number of LSTM layers.
        task (str): the prognostic task (e.g., in-hospital-mortality).
        do (float): dropout hyperparameter to reduce overfitting.
        feats_dim (int): the size of the output features from the LSTM backbone (LSTM final hidden state).
        dense_layer (torch.Tensor): the fully-connected layer that processes backbone features into useful outputs.

    Reviewer:
        Samer A. Mohamed.
    """
    def __init__(self, input_dim=26, num_classes=1, hidden_dim=128, batch_first=True, dropout=0.0, layers_num=1, task='in-hospital-mortality'):
        """
        Class constructor: initializes class parameters.
    
        Args:
            input_dim (int): size of input raw features (from the records).
            num_classes (int): number of output classes from the fully connected layer.
            hidden_dim (int): dimension of hidden units.
            batch_first (bool): whether or not you want the batch size to be the first dimension of the tensor.
            dropout (float): dropout magnitude (hyperparameter).
            layer_num (int): number of LSTM layers.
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
        feats = ht.squeeze() # Squeeze the first unnecessary dimension (3D to 2D)

        # Implement dropout (if present)
        if self.do is not None:
            feats = self.do(feats) # Final processed features

        # The final network output from the FC layer after processed features are further processed into outputs
        out = self.dense_layer(feats)

        # Add non-linear activation (Sigmoid) for classification, otherwise raw output is used for regression
        if self.task == 'in-hospital-mortality':
            out = torch.sigmoid(out) # Add sigmoid for mortality probability, but use raw output for regression (i.e., length of stay)
        
        return out, feats

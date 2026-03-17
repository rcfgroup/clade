"""
Developed on Sunday March 1 2026

Description:

The code provides utility functions for model loading and evaluation. 

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os  
import sys  
import torch
from pipeline.LSTM/ scripts.model import LSTM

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
    """
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Get model metadata
    model_metadata = checkpoint['model_metadata']
    config = checkpoint['config']
    
    # Recreate model with same architecture as training
    model = LSTM(
        input_dim=model_metadata['input_dim'],
        hidden_dim=model_metadata['hidden_dim'],  # Match training config
        batch_first=model_metadata['batch_first'],
        layers_num=model_metadata['layers_num'],    # Match training config
        dropout=model_metadata['dropout']      # Match training config
    )
    
    # Load the state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Set to evaluation mode
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Tasks: {config['tasks']}")
    
    return model, model_metadata, config
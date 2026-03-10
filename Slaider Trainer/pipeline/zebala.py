import os
import torch
import numpy as np
from pathlib import Path

def validate_torch_dataset(file_path, dataset_name, split_name):
    """
    Validate a single torch dataset file.
    
    Args:
        file_path (str): Path to the .pt file
        dataset_name (str): Name of the dataset (for reporting)
        split_name (str): Name of the split (train/val/test)
    
    Returns:
        dict: Validation results with any errors/warnings
    """
    results = {
        'file': file_path,
        'dataset': dataset_name,
        'split': split_name,
        'errors': [],
        'warnings': [],
        'stats': {}
    }
    
    # Check 1: File exists
    if not os.path.exists(file_path):
        results['errors'].append(f"File does not exist: {file_path}")
        return results
    
    # Check 2: File size is non-zero
    file_size = os.path.getsize(file_path)
    results['stats']['file_size_mb'] = file_size / (1024 * 1024)
    if file_size == 0:
        results['errors'].append("File is empty (0 bytes)")
    
    # Check 3: Can load the file
    try:
        data = torch.load(file_path)
        results['stats']['loaded'] = True
    except Exception as e:
        results['errors'].append(f"Cannot load file: {str(e)}")
        return results
    
    # Check 4: Data is a dictionary
    if not isinstance(data, dict):
        results['errors'].append(f"Data is {type(data)}, expected dict")
        return results
    
    # Check 5: Required top-level keys
    required_keys = ['features', 'labels', 'episode_order', 'metadata']
    for key in required_keys:
        if key not in data:
            results['errors'].append(f"Missing required key: '{key}'")
    
    if results['errors']:
        return results
    
    # Check 6: Features structure
    if 'features' in data:
        features = data['features']
        
        # Check for static features
        if 'static' not in features:
            results['errors'].append("Missing 'static' in features")
        else:
            static = features['static']
            if not isinstance(static, dict):
                results['errors'].append("'static' features is not a dictionary")
            elif len(static) == 0:
                results['warnings'].append("No static features found")
            else:
                # Validate each static feature
                for feat_name, feat_tensor in static.items():
                    if not isinstance(feat_tensor, torch.Tensor):
                        results['errors'].append(f"Static feature '{feat_name}' is not a tensor")
                    else:
                        # Check shape: should be (n_episodes, 1)
                        if feat_tensor.dim() != 2 or feat_tensor.shape[1] != 1:
                            results['warnings'].append(
                                f"Static feature '{feat_name}' has unexpected shape: {feat_tensor.shape}"
                            )
        
        # Check for dynamic features
        if 'dynamic' not in features:
            results['errors'].append("Missing 'dynamic' in features")
        else:
            dynamic = features['dynamic']
            if not isinstance(dynamic, dict):
                results['errors'].append("'dynamic' features is not a dictionary")
            elif len(dynamic) == 0:
                results['errors'].append("No dynamic features found")
            else:
                # Validate each dynamic feature
                first_shape = None
                for feat_name, feat_tensor in dynamic.items():
                    if not isinstance(feat_tensor, torch.Tensor):
                        results['errors'].append(f"Dynamic feature '{feat_name}' is not a tensor")
                    else:
                        # Check if it's 1D or 2D
                        if feat_tensor.dim() not in [1, 2]:
                            results['errors'].append(
                                f"Dynamic feature '{feat_name}' has {feat_tensor.dim()} dimensions, expected 1 or 2"
                            )
                        
                        # Check consistency across features
                        if first_shape is None:
                            first_shape = feat_tensor.shape
                        elif feat_tensor.shape != first_shape:
                            results['warnings'].append(
                                f"Dynamic feature '{feat_name}' has shape {feat_tensor.shape}, "
                                f"expected {first_shape} (inconsistent with other features)"
                            )
    
    # Check 7: Labels structure
    if 'labels' in data:
        labels = data['labels']
        if not isinstance(labels, dict):
            results['errors'].append("'labels' is not a dictionary")
        else:
            expected_labels = ['y_m', 'y_d', 'y_los']
            for label in expected_labels:
                if label not in labels:
                    results['warnings'].append(f"Missing label '{label}'")
                else:
                    label_tensor = labels[label]
                    if not isinstance(label_tensor, torch.Tensor):
                        results['errors'].append(f"Label '{label}' is not a tensor")
                    else:
                        # Should be 1D
                        if label_tensor.dim() != 1:
                            results['errors'].append(f"Label '{label}' has {label_tensor.dim()} dimensions, expected 1")
                        
                        # Check label values
                        if label == 'y_m':  # mortality (binary)
                            unique_vals = torch.unique(label_tensor)
                            if not all(v in [0, 1] for v in unique_vals):
                                results['warnings'].append(
                                    f"Mortality label contains values outside [0,1]: {unique_vals.tolist()}"
                                )
                        elif label == 'y_d':  # deterioration (binary)
                            unique_vals = torch.unique(label_tensor)
                            if not all(v in [0, 1] for v in unique_vals):
                                results['warnings'].append(
                                    f"Deterioration label contains values outside [0,1]: {unique_vals.tolist()}"
                                )
                        elif label == 'y_los':  # length of stay (positive)
                            if (label_tensor < 0).any():
                                results['errors'].append("Length of stay contains negative values")
    
    # Check 8: Episode order
    if 'episode_order' in data:
        ep_order = data['episode_order']
        if not isinstance(ep_order, torch.Tensor):
            results['errors'].append("'episode_order' is not a tensor")
        else:
            if ep_order.dim() != 1:
                results['errors'].append(f"'episode_order' has {ep_order.dim()} dimensions, expected 1")
            
            # Check if order is sequential (0,1,2,...)
            expected = torch.arange(len(ep_order), dtype=ep_order.dtype)
            if not torch.all(ep_order == expected):
                results['warnings'].append("'episode_order' is not sequential 0,1,2,...")
    
    # Check 9: Metadata
    if 'metadata' in data:
        metadata = data['metadata']
        if not isinstance(metadata, dict):
            results['errors'].append("'metadata' is not a dictionary")
        else:
            # Check for required metadata fields
            required_metadata = ['dataset_name', 'creation_date']
            for field in required_metadata:
                if field not in metadata:
                    results['warnings'].append(f"Missing metadata field: '{field}'")
            
            if metadata.get('dataset_name') != dataset_name:
                results['warnings'].append(
                    f"Metadata dataset_name '{metadata.get('dataset_name')}' doesn't match expected '{dataset_name}'"
                )
    
    # Check 10: Consistency between components
    if 'features' in data and 'labels' in data and 'episode_order' in data:
        # Get total number of timepoints from dynamic features
        if 'dynamic' in data['features'] and data['features']['dynamic']:
            first_dynamic = next(iter(data['features']['dynamic'].values()))
            n_timepoints = first_dynamic.shape[0] if first_dynamic.dim() == 1 else first_dynamic.shape[0]
            
            # Check label length matches total timepoints
            if 'labels' in data:
                for label_name, label_tensor in data['labels'].items():
                    if len(label_tensor) != n_timepoints:
                        results['errors'].append(
                            f"Label '{label_name}' length ({len(label_tensor)}) doesn't match "
                            f"total timepoints ({n_timepoints})"
                        )
    
    # Collect statistics
    results['stats']['status'] = 'PASS' if not results['errors'] else 'FAIL'
    results['stats']['error_count'] = len(results['errors'])
    results['stats']['warning_count'] = len(results['warnings'])
    
    return results


def validate_all_datasets(train_dir, test_dir, dataset_names):
    """
    Validate all torch dataset files for multiple datasets.
    
    Args:
        train_dir (str): Directory containing training/validation files
        test_dir (str): Directory containing test files
        dataset_names (list): List of dataset names to validate
    
    Returns:
        dict: Validation results for all files
    """
    all_results = {}
    
    for dataset in dataset_names:
        dataset_results = {'train': None, 'val': None, 'test': None}
        
        # Check train files
        train_path = os.path.join(train_dir, dataset, 'train.pt')
        if os.path.exists(train_path):
            dataset_results['train'] = validate_torch_dataset(train_path, dataset, 'train')
        
        # Check validation files
        val_path = os.path.join(train_dir, dataset, 'val.pt')
        if os.path.exists(val_path):
            dataset_results['val'] = validate_torch_dataset(val_path, dataset, 'val')
        
        # Check test files
        test_path = os.path.join(test_dir, dataset, 'test.pt')
        if os.path.exists(test_path):
            dataset_results['test'] = validate_torch_dataset(test_path, dataset, 'test')
        
        all_results[dataset] = dataset_results
    
    return all_results


def print_validation_report(results):
    """
    Print a formatted validation report.
    """
    print("\n" + "="*80)
    print("TORCH DATASET VALIDATION REPORT")
    print("="*80)
    
    total_files = 0
    passed_files = 0
    failed_files = 0
    
    for dataset, splits in results.items():
        print(f"\n📁 Dataset: {dataset}")
        print("-" * 40)
        
        for split_name, split_result in splits.items():
            if split_result is None:
                print(f"  {split_name.upper():<6}: ⚠️  File not found")
                continue
            
            total_files += 1
            status_icon = "✅" if split_result['stats']['status'] == 'PASS' else "❌"
            if split_result['stats']['status'] == 'PASS':
                passed_files += 1
            else:
                failed_files += 1
            
            print(f"  {split_name.upper():<6}: {status_icon} {split_result['file']}")
            print(f"        Size: {split_result['stats']['file_size_mb']:.2f} MB")
            
            if split_result['errors']:
                print(f"        Errors ({len(split_result['errors'])}):")
                for i, err in enumerate(split_result['errors'], 1):
                    print(f"          {i}. ❌ {err}")
            
            if split_result['warnings']:
                print(f"        Warnings ({len(split_result['warnings'])}):")
                for i, warn in enumerate(split_result['warnings'], 1):
                    print(f"          {i}. ⚠️  {warn}")
            
            # Print feature counts if available
            if 'features' in locals():
                pass  # Add feature stats if needed
    
    print("\n" + "="*80)
    print(f"SUMMARY: {passed_files}/{total_files} files passed | {failed_files} failed")
    print("="*80)


def quick_validation_summary(results):
    """
    Print a quick one-line summary per file.
    """
    print("\nQuick Validation Summary:")
    print("-" * 60)
    
    for dataset, splits in results.items():
        for split_name, split_result in splits.items():
            if split_result is None:
                print(f"{dataset} [{split_name}]: ⚠️  MISSING")
            elif split_result['stats']['status'] == 'PASS':
                if split_result['warnings']:
                    print(f"{dataset} [{split_name}]: ⚠️  PASS with {len(split_result['warnings'])} warnings")
                else:
                    print(f"{dataset} [{split_name}]: ✅ PASS")
            else:
                print(f"{dataset} [{split_name}]: ❌ FAIL ({len(split_result['errors'])} errors)")


def inspect_dataset_structure(file_path):
    """
    Print detailed structure of a dataset file.
    """
    data = torch.load(file_path)
    
    print(f"\n📊 Dataset Structure: {os.path.basename(file_path)}")
    print("="*60)
    
    def print_structure(obj, indent=0, max_depth=3, current_depth=0):
        if current_depth > max_depth:
            print(" " * indent + "...")
            return
        
        prefix = " " * indent
        
        if isinstance(obj, dict):
            print(f"{prefix}}}: {len(obj)} keys")
            for i, (key, value) in enumerate(obj.items()):
                if i < 5:  # Limit to first 5 keys
                    print(f"{prefix}  {key}: ", end="")
                    print_structure(value, indent + 4, max_depth, current_depth + 1)
                else:
                    print(f"{prefix}  ... and {len(obj) - 5} more keys")
                    break
        elif isinstance(obj, torch.Tensor):
            print(f"Tensor {tuple(obj.shape)}, {obj.dtype}")
        elif isinstance(obj, list):
            print(f"List[{len(obj)}]")
            if len(obj) > 0 and current_depth < max_depth:
                print_structure(obj[0], indent + 4, max_depth, current_depth + 1)
        else:
            print(f"{type(obj).__name__}")
    
    print_structure(data)


# Example usage
if __name__ == "__main__":
    # Define paths (adjust these to match your setup)
    train_dir = "/var/autofs/home/home/sama11/Slaider/Slaider Trainer/Torch Datasets"  # Your training/validation directory
    test_dir = "/var/autofs/home/home/sama11/Slaider/Slaider Evaluator/Torch Datasets"  # Your test directory
    
    # Datasets to validate
    datasets_to_check = ['CAPAI']  # Add your dataset names here
    
    print("🔍 Starting validation...")
    
    # Run validation
    results = validate_all_datasets(train_dir, test_dir, datasets_to_check)
    
    # Print detailed report
    print_validation_report(results)
    
    # Print quick summary
    quick_validation_summary(results)
    
    # Optional: Inspect a specific file in detail
    # inspect_dataset_structure(os.path.join(train_dir, 'CAPAI', 'train.pt'))
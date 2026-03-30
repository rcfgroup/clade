"""
Developed on Sunday March 1 2026

Description:

The code extracts data from raw task csv files in the preprocessing directory to postprocess and build production torch datasets (if needed). 

Then proceeds to evaluate a benchmark model on a specific dataset, and produce an evaluation report.

@reviewer: Samer Ahmed (sama11@leicester.ac.uk)
@supervisor: Rob Free (rob.free@leicester.ac.uk)
@project: Slaider 
@affiliation: School of Computing and Mathematical Sciences, Univesity of Leicester
"""

import os  
import sys  
import torch
import argparse  
from util import load_model, postprocess_to_torch_format, keep_count_paths, add_counts, generate_predictions, evaluate_calibration, plot_calibration_curve
import numpy as np

def dynamic_progress(current, total, width=50):
    """Print a dynamic progress bar."""
    percent = current / total if total > 0 else 0
    filled = int(width * percent)
    bar = '█' * filled + '░' * (width - filled)
    sys.stdout.write(f'\rProgress: |{bar}| {percent:.1%} ({current}/{total})')
    sys.stdout.flush()

def main():
    """
    Main Script
    """
    # Create command-line argument parser for training
    parser = argparse.ArgumentParser(description="Evaluate a specific model on EHR data.")

    # Dataset name
    parser.add_argument('model', type=str, help="Name of the model to be evaluated (e.g., lstm).")
    parser.add_argument('task', type=str, help="Task to evaluate.")
    parser.add_argument('dataset', type=str, help="Name of the dataset to evaluate the model on (e.g., MIMIC4, CAPAI).")
    parser.add_argument('--pre_dataset_dir', type=str, help="Directory containing preprocessed task datasets.", default=os.path.join(os.path.dirname(__file__), '../../Slaider Preprocessor/Task Datasets'))
    parser.add_argument('--post_dataset_dir', type=str, help="Directory containing postprocessed torch datasets.", default=os.path.join(os.path.dirname(__file__), '../Torch Datasets'))
    parser.add_argument('--checkpoint_dir', type=str, help="Directory containing pretrained models.", default=os.path.join(os.path.dirname(__file__), '../Checkpoints'))
    parser.add_argument('--result_dir', type=str, help="Directory containing evaluation results.", default=os.path.join(os.path.dirname(__file__), '../Results'))

    args, _ = parser.parse_known_args()

    # Read the model
    try:
        model_path = [os.path.join(args.checkpoint_dir, f) for f in os.listdir(args.checkpoint_dir) if f.endswith(".pth") and args.model in f and args.task in f][0]
    except IndexError:
        print(f"No .pth file found containing '{args.model}' and '{args.task}' in {args.checkpoint_dir}")
        exit(1)  
        
    model, model_metadata, config = load_model(task=args.task, checkpoint_path=model_path) 
    is_internal = model_metadata['training_set_metadata']['dataset_name'] == args.dataset                                                                                               # Determine if internal or external dataset
    files_to_evaluate = ['test.pt'] if is_internal else ['train.pt', 'val.pt', 'test.pt']

    # Check if dataset needs conversion
    dataset_path = os.path.join(args.post_dataset_dir, args.dataset)
    files_exist = all(os.path.exists(os.path.join(dataset_path, file)) for file in files_to_evaluate)

    if not files_exist:
        # Check required directories based on dataset type
        required_dirs = ['test']
        if not is_internal:
            required_dirs.append('train')
        
        # Verify all required directories exist
        missing_dirs = [d for d in required_dirs 
                    if not os.path.exists(os.path.join(args.pre_dataset_dir, args.dataset, d))]
        
        if missing_dirs:
            raise FileNotFoundError(
                f"Input directory not found for {'internal' if is_internal else 'external'} dataset: {args.dataset}. "
                f"Missing: {missing_dirs}"
            )
        
        # Create dataset and convert
        os.makedirs(dataset_path, exist_ok=True)
        postprocess_to_torch_format(
            dataset=args.dataset, 
            task_csv_dir=args.pre_dataset_dir, 
            save_post_dir=args.post_dataset_dir, 
            post_mortality=model_metadata['training_set_metadata']['post_mortality']
            )

    # ================= Cluster Creation ==================

    # Initialize the cluster
    if args.task == 'mortality':
        task_key = 'y_m'
    elif args.task == 'deterioration':
        task_key = 'y_d'
    elif args.task == 'los':
        task_key = 'y_los'

    cluster = {
        'features': {
            'static': {},
            'dynamic': {}
        },
        'labels': {},
        'episode_id': [],
        'sub_id': []
    }

    episode_order_increment = 0

    for file in files_to_evaluate:

        # Load the torch dataset
        eval_dataset = torch.load(os.path.join(args.post_dataset_dir, args.dataset, file))

        # Evaluation prerequisites check
        if (('cardiac arrest' not in eval_dataset['metadata']['labels']['names']) or ('mortality' not in eval_dataset['metadata']['labels']['names'])) and args.task == 'deterioration':
            raise ValueError(
                f"Cardiac arrest and mortality labels must be present in case of deterioration assessment."
            )

        # Compatibility checks
        # Label compatibility check
        if (args.task not in eval_dataset['metadata']['labels']['names']):
            raise ValueError(
                f"Task label '{args.task}' not found in dataset labels. "
                f"Available labels: {eval_dataset['metadata']['labels']['names']}"
            )

        # Mortality definition compatibility check
        model_post_mortality = model_metadata['training_set_metadata']['post_mortality']
        dataset_post_mortality = eval_dataset['metadata']['post_mortality']

        if model_post_mortality != dataset_post_mortality:
            raise ValueError(
                f"Mortality definition mismatch: Model uses post_mortality={model_post_mortality}, "
                f"Dataset uses post_mortality={dataset_post_mortality}. "
                f"Delete torch dataset and rerun to reload the correct dataset or check if the preprocessed task files have the correct mortality label."
            )

        # Feature compatibility check
        dataset_features = set(
            eval_dataset['metadata']['dynamic_features']['names'] + 
            eval_dataset['metadata']['static_features']['names']
        )

        model_features = set(
            list(model_metadata['dynamic_feat_description'].keys()) + 
            list(model_metadata['static_feat_description'].keys())
        )

        if not model_features.issubset(dataset_features):
            missing_features = model_features - dataset_features
            raise ValueError(
                f"Feature incompatibility: The following model features are missing from dataset: {missing_features}\n"
                f"Model features: {model_features}\n"
                f"Dataset features: {dataset_features}"
            )

        # Sampling time compatibility check
        model_sample_time = model_metadata['training_set_metadata']['sample_time']
        dataset_sample_time = eval_dataset['metadata']['sample_time']

        if model_sample_time != dataset_sample_time:
            raise ValueError(
                f"Sampling time mismatch: Model uses sample time={model_sample_time} hours, "
                f"Dataset uses sample time={dataset_sample_time} hours. "
                f"Reprocess the dataset or retrain the model with correct sampling time."
            )

        # Update cluster statistics
        if 'stats' not in cluster.keys():
            cluster['stats'] = keep_count_paths(eval_dataset['stats'])  # Copy statistics from first file
        else:
            cluster['stats'] = add_counts(original=eval_dataset['stats'], reduced=cluster['stats'])  # Add statistics from later files

        # Append static features
        for feature in eval_dataset['features']['static'].keys():
            if feature not in cluster['features']['static'].keys():
                cluster['features']['static'][feature] = eval_dataset['features']['static'][feature]
            else:
                cluster['features']['static'][feature] = torch.cat([cluster['features']['static'][feature], eval_dataset['features']['static'][feature]])
        
        # Append dynamic features
        for feature in eval_dataset['features']['dynamic'].keys():
            if feature not in cluster['features']['dynamic'].keys():
                cluster['features']['dynamic'][feature] = eval_dataset['features']['dynamic'][feature]
            else:
                cluster['features']['dynamic'][feature] = torch.cat([cluster['features']['dynamic'][feature], eval_dataset['features']['dynamic'][feature]])

        # Append labels
        for label_key in eval_dataset['labels'].keys():
            if label_key not in cluster['labels'].keys():
                cluster['labels'][label_key] = eval_dataset['labels'][label_key]
            else:
                cluster['labels'][label_key] = torch.cat([cluster['labels'][label_key], eval_dataset['labels'][label_key]])
        
        # Append episode and subject IDs
        cluster['episode_id'].extend(eval_dataset['episode_id'])
        cluster['sub_id'].extend(eval_dataset['sub_id'])
        
        # Append episode order (while maintaining the right corresponding increment per split)
        if 'episode_order' not in cluster.keys():
            cluster['episode_order'] = eval_dataset['episode_order']
        else:
            cluster['episode_order'] = torch.cat([cluster['episode_order'], eval_dataset['episode_order'] + episode_order_increment])
        
        episode_order_increment+=cluster['episode_order'][-1]

    # =============== Execute evaluation here ==================
    # ============== Overal Cluster Evaluation =================

    # Sample size check
    if cluster['stats']['outcome']['subjects']['count'] < 2000 or (args.task != 'los' and cluster['stats']['outcome'][args.task]['count'] < 200):
        print('Error: the cluster is not large enough to produce statistically reliable results.')
        sys.exit(1)

    # Initial EWS existence check
    if 'init_ews' not in cluster['features']['static'].keys():
        print('Error: the cluster does not contain initial EWS recorded for stays. Analysis not possible..')
        sys.exit(1)

    # EWS existence check
    if 'ews' not in cluster['features']['dynamic'].keys():
        print('Error: the cluster does not contain EWS recorded for stays. Analysis not possible..')
        sys.exit(1)

    # Output generation
    cluster['predictions'], _ = generate_predictions(cluster, args.model, model, model_metadata, config)

    # Discrimination
    cluster['importance'] = torch.zeros(len(cluster['episode_order']))
    cluster['critical'] = torch.zeros(len(cluster['episode_order']))
    unique_episodes_num = len(torch.unique(cluster['episode_order']))
    order = 0
    
    # Loop through episodes
    while order < unique_episodes_num:
        
        # Update progress
        dynamic_progress(order, unique_episodes_num)

        # Stay boolean indexing
        bool_idx = cluster['episode_order'] == order

        # Stays with heterogeneous outcomes are split in two
        unique_stay_labels = torch.unique(cluster['labels'][task_key][bool_idx])

        if (0 in unique_stay_labels and 1 in unique_stay_labels):
            # Split heterogeneous stays by splitting different outcomes into separate sub-stays
            zeros_mask = (bool_idx) & (cluster['labels'][task_key] == 0)  # For hybrid-outcome stays, zeros are found last in stay labels
            zeros_locs = torch.where(zeros_mask)[0]  # Get the indices where ground truth outcome is zero
            
            if len(zeros_locs) > 0:
                # Get the first zero location
                first_zero_idx = zeros_locs[0].item()

                # Update from that index onward
                cluster['episode_order'][first_zero_idx:] = cluster['episode_order'][first_zero_idx:] + 1
                unique_episodes_num+=1

                # Replicate the static features (since static features are on a per-stay basis, unlike other keys which are on a per-sample basis)
                for feat in cluster['features']['static'].keys():
                    before = cluster['features']['static'][feat][:order]
                    after = cluster['features']['static'][feat][order:]
                    new_value = cluster['features']['static'][feat][order]
                    cluster['features']['static'][feat] = torch.cat([before, new_value, after])

        # Weighting scheme
        bool_idx = cluster['episode_order'] == order  # Recalculate bool_idx in case splitting took place

        stay_bins_num = (bool_idx).sum().item()
        stay_mortality_outcome = torch.round(cluster['labels']['y_m'][bool_idx][-1]).item() == 1.0  # Mortality (bool)
        stay_deterioration_outcome = torch.round(cluster['labels']['y_d'][bool_idx][0]).item() == 1.0  # Deterioration (bool)
        stay_cardiac_arrest = torch.round(cluster['labels']['arrest'][bool_idx][0]).item() == 1.0  # Cardiac arrest (bool)

        if args.task == 'mortality':
            # Identify weighting scheme based on outcome, time and critical decision making
            if (stay_bins_num * model_sample_time < 24.0):
                # Equal weighting in case of short stays
                cluster['importance'][bool_idx] = 1.0 / stay_bins_num
                cluster['critical'][bool_idx] = 1.0
            else:
                # Compute critical timings
                if stay_mortality_outcome:
                    # Critical intervention period
                    hours_before_event_1 = 24.0
                    hours_before_event_2 = 6.0
                else:
                    # Critical monitoring to issue discharge
                    hours_before_event_1 = 72.0
                    hours_before_event_2 = 12.0

                # Associated bins
                b1 = max(0, int(stay_bins_num - round(hours_before_event_1/model_sample_time)))     # critical bin index #1
                b2 = int(stay_bins_num - round(hours_before_event_2/model_sample_time) - 1)         # critical bin index #2

                # Label critical intervention period in the cluster data
                episode_start = (torch.where(bool_idx)[0][0]).item()
                cluster['critical'][episode_start+b1:episode_start+b2] = 1.0
        elif args.task == 'deterioration':
            """
            # Identify weighting scheme based on outcome and EWS
            if (not stay_deterioration_outcome) or (stay_bins_num * model_sample_time < 24.0):
                # Equal weighting in case no deterioration occurs, whether initial vital signs are good or bad (no status change to worse)
                # Also, equal weighting in case of short stays (whether deterioration occurs or not)
                cluster['importance'][bool_idx] = 1.0 / (bool_idx).sum().item()
            else:
                # Compute critical timings
                high_ews_indices = torch.nonzero(cluster['features']['dynamic']['ews'][bool_idx] >= 5)
                if len(high_ews_indices) > 0:
                    b1 = high_ews_indices[0].item()
                else:
                    b1 = int(stay_bins_num/3)   # No high EWS → no deterioration onset detected using standard clinical means
                if (stay_cardiac_arrest) and (not stay_mortality_outcome):
                    b2 = int(stay_bins_num - 1)
                else:
                    b2 = int(stay_bins_num - round(24.0/model_sample_time) - 1)
            """

        # Increment order
        order+=1

    # Evaluate calibration
    print('Starting Cluster Calibration Analysis..')
    if args.task != 'los':  # Only for binary classification tasks
        # Evaluate on two bands: critical and non-critical
        for criticality in [0.0, 1.0]:
            # Criticality band
            sub_id_tensor = torch.tensor(cluster['sub_id'], dtype=torch.long)
            criticality_idx = torch.round(cluster['critical']) == round(criticality)      
        
            calibration_results = evaluate_calibration(
                labels=cluster['labels'][task_key][criticality_idx],
                predictions=cluster['predictions'][criticality_idx],
                patient_ids=sub_id_tensor[criticality_idx].numpy(),  # Patient IDs for bootstrapping
                n_bootstrap=1000
            )
            
            # Optionally save results
            import json
            def convert_to_serializable(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                if isinstance(obj, np.floating):
                    return float(obj)
                if isinstance(obj, np.integer):
                    return int(obj)
                raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
            
            if is_internal:
                dataset_internal_marker = 'internal'
            else:
                dataset_internal_marker = 'external'

            os.makedirs(os.path.join(args.result_dir, args.dataset), exist_ok=True)
            
            with open(os.path.join(args.result_dir, args.dataset, f'calibration_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}_criticality_{criticality}.json'), 'w') as f:
                json.dump(calibration_results, f, indent=2, default=convert_to_serializable)
            
            # Plot calibration curve
            plot_calibration_curve(calibration_results['point_estimates'], 
                                save_path=os.path.join(args.result_dir, args.dataset, f'calibration_curve_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}_criticality_{criticality}.png'))
            
if __name__ == '__main__':
    main()
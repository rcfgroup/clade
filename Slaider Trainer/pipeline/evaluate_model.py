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
from util import (
    load_model, 
    postprocess_to_torch_format, 
    keep_count_paths, 
    add_counts, 
    generate_predictions, 
    evaluate_calibration, 
    plot_calibration_curve, 
    soft_threshold_decision, 
    chaos_detection, 
    sliding_risk_detector,
    compute_discrimination_metrics_with_rubin, 
    convert_to_serializable, 
    get_stay_lengths, 
    compute_length_of_stay_metrics, 
    print_length_of_stay_report,
    create_ethnicity_subgroups,
    generate_ipw_weights_multigroup,
    check_covariate_balance_multigroup
)
import numpy as np
import json
import pandas as pd
from scipy import stats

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
    is_internal = model_metadata['training_set_metadata']['dataset_name'] == args.dataset                                                                                               # Determine: internal or external dataset?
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
        
        # Create dataset and convert to torch files
        os.makedirs(dataset_path, exist_ok=True)
        postprocess_to_torch_format(
            dataset=args.dataset, 
            task_csv_dir=args.pre_dataset_dir, 
            save_post_dir=args.post_dataset_dir, 
            post_mortality=model_metadata['training_set_metadata']['post_mortality']
            )

    # Dataset marker identification for later stages
    if is_internal:
        dataset_internal_marker = 'internal'
    else:
        dataset_internal_marker = 'external'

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
        'episode_id': [], # Episode ID's
        'sub_id': []      # Subject ID's
    }

    episode_order_increment = 0

    for file in files_to_evaluate:

        # Load the torch dataset
        eval_dataset = torch.load(os.path.join(args.post_dataset_dir, args.dataset, file))

        # Add cluster covariate variables for subgroup analysis later
        if 'covariates' not in cluster:
            cluster['covariates'] = {item: None for item in ['morbidity', 'age', 'gender', 'init_ews', 'race'] if item in eval_dataset['features']['static'].keys()} # Subgroup covariates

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

        # Mortality definition compatibility check across model and evaluation dataset
        model_post_mortality = model_metadata['training_set_metadata']['post_mortality']
        dataset_post_mortality = eval_dataset['metadata']['post_mortality']

        if model_post_mortality != dataset_post_mortality:
            raise ValueError(
                f"Mortality definition mismatch: Model uses post_mortality={model_post_mortality}, "
                f"Dataset uses post_mortality={dataset_post_mortality}. "
                f"Delete torch dataset and rerun to reload the correct dataset or check if the preprocessed task files have the correct mortality label."
            )

        # Feature compatibility check across model and evaluation dataset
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

        # Sampling time compatibility check across model and evaluation dataset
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
            if file != "val.pt":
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

        # Append covariates that exist in the dataset from which the cluster is derived
        for covariate in cluster['covariates'].keys():
            if cluster['covariates'][covariate] == None:
                cluster['covariates'][covariate] = eval_dataset['features']['static'][covariate]
            else:
                cluster['covariates'][covariate] = torch.cat([cluster['covariates'][covariate], eval_dataset['features']['static'][covariate]])
        
        # Append episode order (while maintaining the right corresponding increment per split)
        if 'episode_order' not in cluster.keys():
            cluster['episode_order'] = eval_dataset['episode_order']
        else:
            cluster['episode_order'] = torch.cat([cluster['episode_order'], eval_dataset['episode_order'] + episode_order_increment])
        
        episode_order_increment += eval_dataset['episode_order'].max().item() + 1

    # Subject ID tensor
    sub_id_tensor = torch.tensor(cluster['sub_id'], dtype=torch.long)

    # Aggregate patient ID's per unique stay, in order
    _, first_indices = np.unique(cluster['episode_order'].numpy(), 
            return_index=True)
    task_agg_patients = np.array(cluster['sub_id'])[first_indices]             # Aggregated patient IDs per stay
    
    # =============== Execute evaluation here ==================
    # ============== Overal Cluster Evaluation =================

    # Sample size check
    MIN_SIGNIFICANT_FIGURE = 2000  # Minimum required number of patients in the cluster
    MIN_SIGNIFICANT_POSITIVE = 200 # Minimum required number of positive cases in the cluster
    if cluster['stats']['outcome']['subjects']['count'] < MIN_SIGNIFICANT_FIGURE or (args.task != 'los' and cluster['stats']['outcome'][args.task]['count'] < MIN_SIGNIFICANT_POSITIVE):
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

    # Covariate size check (must match the number of unique episodes)
    unique_episodes_num = len(torch.unique(cluster['episode_order']))
    for covariate in cluster['covariates'].keys():
        assert len(cluster['covariates'][covariate]) == unique_episodes_num, f"Length mismatch: {cluster['covariates'][covariate]} vs {unique_episodes_num}"

    # =============== Computing Discrimination Metrics ===============
    
    if args.task != 'los':  # Only for stay profile discrimination tasks, not length-of-stay task

        print('Starting Cluster Discrimination Analysis..')
        cluster['critical'] = torch.zeros(len(cluster['episode_order']))     # Criticality tensor (which time samples are critical and which are not)

        # Stay-aggregated outcomes, labels and patient ID's
        task_agg_pass = torch.zeros(unique_episodes_num)                     # Initialize all episode discriminative results to fail, until proven otherwise in the analysis
        task_agg_labels = torch.zeros(unique_episodes_num)                   # Aggregated labels per stay
        task_agg_chaos = torch.zeros(unique_episodes_num)                    # Aggregated chaos incidents on stay level (when was the model unable to make a reliable decision??)
        
        # Loop through episodes
        order = 0
        while order < unique_episodes_num:
            
            # Update progress on the shell display
            dynamic_progress(order, unique_episodes_num)

            # Aggregate stay outcomes
            bool_idx = cluster['episode_order'] == order
            stay_bins_num = (bool_idx).sum().item()                          # Number of bins in the stay

            episode_start = (torch.where(bool_idx)[0][0]).item()
            episode_end = episode_start + stay_bins_num

            if args.task == 'mortality':
                # Mortality outcome for stay (bool: False->negative, True->positive)
                stay_mortality_outcome = torch.round(cluster['labels']['y_m'][bool_idx][-1]).item() == 1.0  

                # Identify stay outcome based on sample outcome, time and critical decision making
                if (stay_bins_num * model_sample_time < 24.0):
                    # Criticality spans the entirity of short stays
                    cluster['critical'][bool_idx] = 1.0

                    # Aggregate stay outcomes
                    # For short stays: predictions must consistently align with threshold requirements
                    task_agg_pass[order] = int(soft_threshold_decision((cluster['predictions'][bool_idx]).numpy(), is_deteriorated=stay_mortality_outcome, threshold=model_metadata['tau']))
                    task_agg_labels[order] = int(stay_mortality_outcome)
                else:
                    # Compute critical timings
                    if stay_mortality_outcome:
                        # Critical intervention period for mortality stays (hours before event)
                        hours_before_event_1 = 24.0
                        #hours_before_event_2 = 6.0
                    else:
                        # Critical monitoring to issue discharge for survival stays (hours before event)
                        hours_before_event_1 = 24.0
                        #hours_before_event_2 = 12.0

                        # Maximum duration of sustained high risk in survival profiles
                        max_sustained_high_risk_duration = 6.0 

                    # Label critical intervention period in the cluster data
                    # Associated bins
                    b1 = episode_start + max(0, int(stay_bins_num - round(hours_before_event_1/model_sample_time)))     # critical bin index #1
                    #b2 = episode_start + int(stay_bins_num - round(hours_before_event_2/model_sample_time) - 1)         # critical bin index #2

                    # Compute pass label for critical period (must consistently align with threshold in that region)
                    critical_pass = soft_threshold_decision((cluster['predictions'][b1:episode_end]).numpy(), is_deteriorated=stay_mortality_outcome, threshold=model_metadata['tau'])

                    # Compute pass label for non-critical period
                    # Consecutive predictions must be correlated with no frequent probability jumps within any 24 hour durations
                    # Otherwise, the model is chaotic
                    if b1 > episode_start:
                        non_critical_pass = not chaos_detection((cluster['predictions'][episode_start:b1]).numpy(), sample_time_hours=model_sample_time)
                    else:
                        non_critical_pass = True

                    if stay_mortality_outcome:
                        task_agg_pass[order] = int(critical_pass and non_critical_pass)
                    else:
                        # Additional rule for survival profiles: No sustained high risk beyond "max_sustained_high_risk_duration" hours anywhere in the stay
                        no_sustained_high_risk = not sliding_risk_detector((cluster['predictions'][bool_idx]).numpy(), bin_num = round(max_sustained_high_risk_duration/model_sample_time),
                            threshold=model_metadata['tau'])
                        task_agg_pass[order] = int(critical_pass and non_critical_pass and no_sustained_high_risk)

                    # For long stays: criticality is set to True only for critical periods (close to discharge or death)
                    task_agg_labels[order] = int(stay_mortality_outcome)
                    cluster['critical'][b1:episode_end] = 1.0

            elif args.task == 'deterioration':
                # Deterioration outcome for stay (bool: False->negative, True->positive)
                # CHANGE nOTE: the idea of deterioration evaluaction is going to sac'd in favor of a unified risk score and evaluation of particular deterioration cases (ventilation, switch to ICU, etc.)
                # CHANGE nOTE: the old definition of deterioration should be richer (ventilation, switch to ICU, etc.) and more focused on instantaneous deterioration periods
                stay_deterioration_outcome = torch.round(cluster['labels']['y_d'][bool_idx][0]).item() == 1.0

                # Identify stay outcome based on sample outcome and EWS
                if (not stay_deterioration_outcome) or (stay_bins_num * model_sample_time < 24.0):
                    # Criticality spans the entirity of short or non-deteriorated stays
                    cluster['critical'][bool_idx] = 1.0

                    # Aggregate stay outcomes
                    # For short or not deteriorated stays: predictions must consistently align with threshold requirements
                    task_agg_pass[order] = int(soft_threshold_decision((cluster['predictions'][bool_idx]).numpy(), is_deteriorated=stay_deterioration_outcome, threshold=model_metadata['tau']))
                    task_agg_labels[order] = int(stay_deterioration_outcome)
                else:
                    # Compute critical timings
                    # In deterioration, a critical time window starts with high EWS or assumed to start around first 1/3 of stay
                    high_ews_indices = torch.nonzero(cluster['features']['dynamic']['ews'][bool_idx] >= 5)
                    if len(high_ews_indices) > 0:
                        b1 = episode_start + high_ews_indices[0].item()
                    else:
                        b1 = episode_start + int(stay_bins_num/3)   # No high EWS → no deterioration onset detected using standard clinical means

                    # Compute pass label for critical period
                    # For deterioration, we might have hybrid labels (as in deteriorated then stabilized)
                    positive_outcome_period = torch.nonzero((cluster['labels']['y_d'] == 1.0) & bool_idx).squeeze()
                    negative_outcome_period = torch.nonzero((cluster['labels']['y_d'] == 0.0) & bool_idx).squeeze() # For mixed deterioration profile, also compute stabilization period

                    if len(positive_outcome_period) > 0:
                        # The deterioration prediction must be consistently above threshold for the positive outcome period
                        critical_pass_positive = soft_threshold_decision((cluster['predictions'][positive_outcome_period]).numpy(), is_deteriorated=True, threshold=model_metadata['tau'])
                    else:
                        critical_pass_positive = True

                    if len(negative_outcome_period) * model_sample_time >= 5:
                        # Assume stability period is meaningful only if at least 5 hours have passed since stabilization confirmation
                        # The stability period must be consistently below threshold for the stabilization period
                        critical_pass_negative = soft_threshold_decision((cluster['predictions'][negative_outcome_period]).numpy(), is_deteriorated=False, threshold=model_metadata['tau'])
                    else:
                        critical_pass_negative = True

                    # Pass during critical period is governed by success in both deteriorated and stability profiles
                    critical_pass = critical_pass_positive and critical_pass_negative

                    # Compute pass label for non-critical period
                    if b1 > episode_start:
                        # Consecutive predictions must be correlated with no frequent probability jumps within any 24 hour durations
                        # Otherwise, the model is chaotic
                        non_critical_pass = not chaos_detection((cluster['predictions'][episode_start:b1]).numpy(), sample_time_hours=model_sample_time)
                    else:
                        non_critical_pass = True

                    task_agg_pass[order] = int(critical_pass and non_critical_pass)
                    task_agg_labels[order] = int(stay_deterioration_outcome)
                    cluster['critical'][b1:episode_end] = 1.0

            # Check if the model was chaotic during the stay (rejected from a clinical perspective, can't contribute to FP and FN)
            task_agg_chaos[order] = int(chaos_detection((cluster['predictions'][bool_idx]).numpy(), sample_time_hours=model_sample_time))
            
            # Increment order
            order+=1
        """
        # Compute metrics
        # Use Rubin's rules for within-patient correlation
        print("\n" + "="*60)
        print("DISCRIMINATION RESULTS (Rubin's Rules)")
        print("="*60)

        metrics = compute_discrimination_metrics_with_rubin(
            task_agg_pass, task_agg_labels, task_agg_chaos, task_agg_patients, n_subsamples=100
        )
        
        print(f"Sensitivity: {metrics['sensitivity']['estimate']:.3f} "
            f"(95% CI: {metrics['sensitivity']['ci_lower']:.3f}–{metrics['sensitivity']['ci_upper']:.3f})")
        print(f"Specificity: {metrics['specificity']['estimate']:.3f} "
            f"(95% CI: {metrics['specificity']['ci_lower']:.3f}–{metrics['specificity']['ci_upper']:.3f})")
        print(f"Rejection Rate: {metrics['rejection_rate']['estimate']:.3f} "
            f"(95% CI: {metrics['rejection_rate']['ci_lower']:.3f}–{metrics['rejection_rate']['ci_upper']:.3f})")
        print(f"Precision: {metrics['precision']['estimate']:.3f} "
            f"(95% CI: {metrics['precision']['ci_lower']:.3f}–{metrics['precision']['ci_upper']:.3f})")

        # Save results
        os.makedirs(os.path.join(args.result_dir, args.dataset), exist_ok=True)
        results = {
            'task': args.task,
            'model': args.model,
            'dataset': args.dataset,
            'metrics': metrics,
            'n_stays': len(task_agg_labels),
            'n_patients': len(np.unique(task_agg_patients)),
            'positive_rate': float(task_agg_labels.sum() / len(task_agg_labels))
        }

        with open(os.path.join(args.result_dir, args.dataset, f'discrimination_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}.json'), 'w') as f:
            json.dump(results, f, indent=2, default=convert_to_serializable)
    
    # =============== Computing Calibration Metrics ===============

    # Evaluate calibration
    if args.task != 'los':  # Only for binary classification tasks
        print('Starting Cluster Calibration Analysis..')

        # Evaluate on entire cluster first
        print('Entire Cluster..')
        calibration_results = evaluate_calibration(
                labels=cluster['labels'][task_key],
                predictions=cluster['predictions'],
                patient_ids=sub_id_tensor.numpy(),  # Patient IDs for bootstrapping
                n_bootstrap=100
            )

        # Save results
        os.makedirs(os.path.join(args.result_dir, args.dataset), exist_ok=True)
        with open(os.path.join(args.result_dir, args.dataset, f'calibration_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}_criticality_ALL.json'), 'w') as f:
            json.dump(calibration_results, f, indent=2, default=convert_to_serializable)

        # Plot calibration curve
        plot_calibration_curve(calibration_results['point_estimates'], 
                            save_path=os.path.join(args.result_dir, args.dataset, f'calibration_curve_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}_criticality_ALL.png'))

        # Evaluate on two bands: critical and non-critical
        for criticality in [0.0, 1.0]:
            # Criticality band
            criticality_idx = torch.round(cluster['critical']) == round(criticality)    

            print(f'Criticality Band {criticality}...')
            calibration_results = evaluate_calibration(
                labels=cluster['labels'][task_key][criticality_idx],
                predictions=cluster['predictions'][criticality_idx],
                patient_ids=sub_id_tensor[criticality_idx].numpy(),  # Patient IDs for bootstrapping
                n_bootstrap=100
            )

            with open(os.path.join(args.result_dir, args.dataset, f'calibration_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}_criticality_{criticality}.json'), 'w') as f:
                json.dump(calibration_results, f, indent=2, default=convert_to_serializable)
            
            # Plot calibration curve
            plot_calibration_curve(calibration_results['point_estimates'], 
                                save_path=os.path.join(args.result_dir, args.dataset, f'calibration_curve_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}_criticality_{criticality}.png'))
   
    # =============== Computing Regression Metrics ===============

    # Evaluate regression
    if args.task == 'los':
        print('Starting Cluster Regression Analysis..')
        regression_results = {}

        # Characterize time samples in terms of associated stay length and remaining los duration
        cluster['episode_length'] = get_stay_lengths(cluster['episode_order'])
        short_idx = cluster['episode_length'] * model_sample_time <= 24     # Short stays (<= 24 hours)
        medium_idx = (cluster['episode_length'] * model_sample_time > 24) & (cluster['episode_length'] * model_sample_time < 72)    # Medium stays (between 24 and 72 hours)
        long_idx = cluster['episode_length'] * model_sample_time >= 72  # Long stays (>= 72 hours)
        early_idx = cluster['labels'][task_key] > 72.0    # Early times in stays (> 72 hrs before discharge/death)
        late_idx = cluster['labels'][task_key] <= 72.0    # Late times in stays (<= 72 hrs before discharge/death)

        # Perform analysis on full cluster
        regression_results['cluster'] = compute_length_of_stay_metrics(predictions=cluster['predictions'], labels=cluster['labels'][task_key], patient_ids=sub_id_tensor)
        print_length_of_stay_report(regression_results['cluster'], cluster_name='All Stays')

        # Perform analysis on short stays alone
        unique_subperiod_patient_num = torch.unique(sub_id_tensor[short_idx]).numel()
        if unique_subperiod_patient_num >= MIN_SIGNIFICANT_FIGURE:
            regression_results['short'] = compute_length_of_stay_metrics(predictions=cluster['predictions'][short_idx], labels=cluster['labels'][task_key][short_idx], patient_ids=sub_id_tensor[short_idx])
            print_length_of_stay_report(regression_results['short'], cluster_name='Short Stays')
        else:
            print('Short stays are not statistically significant, skipping regression analysis..')

        # Perform analysis on medium stays alone
        unique_subperiod_patient_num = torch.unique(sub_id_tensor[medium_idx]).numel()
        if unique_subperiod_patient_num >= MIN_SIGNIFICANT_FIGURE:
            regression_results['medium'] = compute_length_of_stay_metrics(predictions=cluster['predictions'][medium_idx], labels=cluster['labels'][task_key][medium_idx], patient_ids=sub_id_tensor[medium_idx])
            print_length_of_stay_report(regression_results['medium'], cluster_name='Medium Stays')
        else:
            print('Medium stays are not statistically significant, skipping regression analysis..')

        # Perform analysis on long stays alone
        unique_subperiod_patient_num = torch.unique(sub_id_tensor[long_idx]).numel()
        if unique_subperiod_patient_num >= MIN_SIGNIFICANT_FIGURE:
            regression_results['long'] = compute_length_of_stay_metrics(predictions=cluster['predictions'][long_idx], labels=cluster['labels'][task_key][long_idx], patient_ids=sub_id_tensor[long_idx])
            print_length_of_stay_report(regression_results['long'], cluster_name='Long Stays')
        else:
            print('Long stays are not statistically significant, skipping regression analysis..')

        # Perform analysis on early time samples alone
        unique_subperiod_patient_num = torch.unique(sub_id_tensor[early_idx]).numel()
        if unique_subperiod_patient_num >= MIN_SIGNIFICANT_FIGURE:
            regression_results['early'] = compute_length_of_stay_metrics(predictions=cluster['predictions'][early_idx], labels=cluster['labels'][task_key][early_idx], patient_ids=sub_id_tensor[early_idx])
            print_length_of_stay_report(regression_results['early'], cluster_name='Early Stays')
        else:
            print('Early stays are not statistically significant, skipping regression analysis..')

        # Perform analysis on late time samples alone
        unique_subperiod_patient_num = torch.unique(sub_id_tensor[late_idx]).numel()
        if unique_subperiod_patient_num >= MIN_SIGNIFICANT_FIGURE:
            regression_results['late'] = compute_length_of_stay_metrics(predictions=cluster['predictions'][late_idx], labels=cluster['labels'][task_key][late_idx], patient_ids=sub_id_tensor[late_idx])
            print_length_of_stay_report(regression_results['late'], cluster_name='Late Stays')
        else:
            print('Late stays are not statistically significant, skipping regression analysis..')

        # Save regression results     
        os.makedirs(os.path.join(args.result_dir, args.dataset), exist_ok=True)
            
        with open(os.path.join(args.result_dir, args.dataset, f'regression_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}.json'), 'w') as f:
            json.dump(regression_results, f, indent=2, default=convert_to_serializable)
 
    # =============== Inter-cluster Evaluation ===============

    if not is_internal:
        # Internal and external clusters' result directories
        internal_data_dir = os.path.join(args.result_dir, model_metadata['training_set_metadata']['dataset_name'])
        external_data_dir = os.path.join(args.result_dir, args.dataset)

        # Check if internal cluster data is available in the results file to compare against
        if os.path.isdir(internal_data_dir):
            # Loop over files in the directory
            for filename in os.listdir(internal_data_dir):
                if args.task != 'los':
                    # Discrmination
                    if filename == f"discrimination_internal_{args.model}_{config['ID']}_{args.task}.json":
                        print('Starting Inter-Cluster Discrimination Analysis..')

                        # Load internal discrimination data
                        with open(os.path.join(internal_data_dir,filename), 'r') as f:
                            internal_data = json.load(f)

                        # Load current external discrimination data
                        external_file = f"discrimination_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}.json"
                        with open(os.path.join(external_data_dir, external_file), 'r') as f:
                            external_data = json.load(f)
                        external_data['intercluster'] = {
                            'sensitivity': {},
                            'specificity': {},
                            'rejection_rate': {},
                            'precision': {}
                        }

                        print("\n" + "="*60)
                        print("Inter-Cluster DISCRIMINATION RESULTS")
                        print("="*60)

                        # Calculate inter-cluster discrimination metrics
                        for disc_key in external_data['intercluster'].keys():
                            est_int = internal_data['metrics'][disc_key]['estimate']
                            est_ext = external_data['metrics'][disc_key]['estimate']
                            se_int  = internal_data['metrics'][disc_key]['standard_error']
                            se_ext  = external_data['metrics'][disc_key]['standard_error']
                            df_int  = internal_data['metrics'][disc_key]['df']
                            df_ext  = external_data['metrics'][disc_key]['df']

                            difference = est_int - est_ext
                            inter_se = np.sqrt(se_int**2 + se_ext**2)

                            # Satterthwaite approximation for combined degrees of freedom
                            if (se_int**2 + se_ext**2) > 0:
                                df_combined = (se_int**2 + se_ext**2)**2 / (
                                    (se_int**2)**2 / (df_int + 1e-8) +
                                    (se_ext**2)**2 / (df_ext + 1e-8)
                                )
                            else:
                                df_combined = min(df_int, df_ext)

                            t_crit = stats.t.ppf(0.975, df_combined)

                            external_data['intercluster'][disc_key]['estimate']  = difference
                            external_data['intercluster'][disc_key]['ci_lower']  = difference - t_crit * inter_se
                            external_data['intercluster'][disc_key]['ci_upper']  = difference + t_crit * inter_se
                            external_data['intercluster'][disc_key]['df']        = df_combined

                            ci_contains_zero = (external_data['intercluster'][disc_key]['ci_lower'] < 0) and (external_data['intercluster'][disc_key]['ci_upper'] > 0)
                            difference_status = "Not significant" if ci_contains_zero else "Significant"

                            # Print results
                            print(f"Difference in {disc_key}: {difference:.3f} "
                                f"(95% CI: {external_data['intercluster'][disc_key]['ci_lower']:.3f}–{external_data['intercluster'][disc_key]['ci_upper']:.3f}) "
                                f"Significance: {difference_status}")

                        # Save results
                        with open(os.path.join(external_data_dir, external_file), 'w') as f:
                            json.dump(external_data, f, indent=2, default=convert_to_serializable)
                else:
                    # Regression
                    if filename == f"regression_internal_{args.model}_{config['ID']}_{args.task}.json":
                        print('Starting Inter-Cluster Regression Analysis..')

                        # Load internal regression data
                        with open(os.path.join(internal_data_dir,filename), 'r') as f:
                            internal_data = json.load(f)

                        # Load current external discrimination data
                        external_file = f"regression_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}.json"
                        with open(os.path.join(external_data_dir, external_file), 'r') as f:
                            external_data = json.load(f)

                        external_data['intercluster'] = {
                            'mean_signed_error': {},
                            'mae': {},
                            'rmse': {},
                            'mape': {},
                            'clinical_within_24h': {},
                            'clinical_early_24h': {},
                            'clinical_late_24h': {}
                        }

                        print("\n" + "="*60)
                        print("Inter-Cluster REGRESSION RESULTS")
                        print("="*60)

                        # Calculate inter-cluster regression metrics
                        for reg_key in external_data['intercluster'].keys():
                            mean_int = internal_data['cluster']['bootstrap'][reg_key]['mean']
                            mean_ext = external_data['cluster']['bootstrap'][reg_key]['mean']
                            std_int  = internal_data['cluster']['bootstrap'][reg_key]['std']
                            std_ext  = external_data['cluster']['bootstrap'][reg_key]['std']
                            ci_lo_int = internal_data['cluster']['bootstrap'][reg_key]['ci_lower']
                            ci_hi_int = internal_data['cluster']['bootstrap'][reg_key]['ci_upper']
                            ci_lo_ext = external_data['cluster']['bootstrap'][reg_key]['ci_lower']
                            ci_hi_ext = external_data['cluster']['bootstrap'][reg_key]['ci_upper']

                            difference = mean_int - mean_ext

                            # Convert each percentile CI back to an approximate SE
                            # (percentile CI is asymmetric, so average the two half-widths)
                            se_int = (ci_hi_int - ci_lo_int) / (2 * 1.96)
                            se_ext = (ci_hi_ext - ci_lo_ext) / (2 * 1.96)
                            inter_se = np.sqrt(se_int**2 + se_ext**2)

                            # Bootstrap CIs are large-sample by nature, so 1.96 is appropriate here
                            external_data['intercluster'][reg_key]['mean']     = difference
                            external_data['intercluster'][reg_key]['ci_lower'] = difference - 1.96 * inter_se
                            external_data['intercluster'][reg_key]['ci_upper'] = difference + 1.96 * inter_se


                            ci_contains_zero = (external_data['intercluster'][reg_key]['ci_lower'] < 0) and (external_data['intercluster'][reg_key]['ci_upper'] > 0)
                            difference_status = "Not significant" if ci_contains_zero else "Significant"

                            # Print results
                            print(f"Difference in {reg_key}: {difference:.3f} "
                                f"(95% CI: {external_data['intercluster'][reg_key]['ci_lower']:.3f}–{external_data['intercluster'][reg_key]['ci_upper']:.3f}) "
                                f"Significance: {difference_status}")

                        # Save results
                        with open(os.path.join(external_data_dir, external_file), 'w') as f:
                            json.dump(external_data, f, indent=2, default=convert_to_serializable)
 """
    # =============== Sub-Group Analysis ===============

    # Limit sub-group analysis to external datasets only
    # Justification: internal datasets usually don't have statistically significant subgroup counts because they're small
    if not is_internal:
        # Loop over desired subgroup covariates
        for covariate in ['age', 'gender', 'race']:
            # Create subgroups for the covariate
            if covariate == 'age':
                # Age subgroups
                subgroups = {
                    '>=65': {
                        'mask': cluster['covariates']['age'] >= 65, # Tensor
                        'count': torch.sum(cluster['covariates']['age'] >= 65).item(), # int
                        'num_label': 0
                    },
                    '<65': {
                        'mask': cluster['covariates']['age'] < 65, # Tensor
                        'count': torch.sum(cluster['covariates']['age'] < 65).item(), # int
                        'num_label': 1
                    }
                    }   
                subgroups['>=65']['task_agg_patients'] = task_agg_patients[subgroups['>=65']['mask'].numpy()] # Numpy array
                subgroups['<65']['task_agg_patients'] = task_agg_patients[subgroups['<65']['mask'].numpy()] # Numpy array
                if args.task != 'los':
                    subgroups['>=65']['task_agg_pass'] = task_agg_pass[subgroups['>=65']['mask']] # Tensor
                    subgroups['>=65']['task_agg_labels'] = task_agg_labels[subgroups['>=65']['mask']] # Tensor
                    subgroups['>=65']['task_agg_chaos'] = task_agg_chaos[subgroups['>=65']['mask']] # Tensor
                    subgroups['>=65']['adverse_count'] = torch.sum(subgroups['>=65']['task_agg_labels'] == 1).item() # int
                    subgroups['<65']['task_agg_pass'] = task_agg_pass[subgroups['<65']['mask']] # Tensor
                    subgroups['<65']['task_agg_labels'] = task_agg_labels[subgroups['<65']['mask']] # Tensor
                    subgroups['<65']['task_agg_chaos'] = task_agg_chaos[subgroups['<65']['mask']] # Tensor
                    subgroups['<65']['adverse_count'] = torch.sum(subgroups['<65']['task_agg_labels'] == 1).item() # int
                
                # Covariates to be balanced
                balance_covariates = [cov for cov in ['gender', 'morbidity', 'init_ews', 'insurance', 'status', 'race'] if cov in cluster['covariates']] 

            elif covariate == 'gender':
                # Gender subgroups
                subgroups = {
                    'male': {
                        'mask': cluster['covariates']['gender'] == 2, # Tensor (2 is the code for male from the preprocessing stage)
                        'count': torch.sum(cluster['covariates']['gender'] == 2).item(), # int
                        'num_label': 0
                    },
                    'female': {
                        'mask': cluster['covariates']['gender'] == 1, # Tensor (1 is the code for female from the preprocessing stage)
                        'count': torch.sum(cluster['covariates']['gender'] == 1).item(), # int
                        'num_label': 1
                    }
                    }
                subgroups['male']['task_agg_patients'] = task_agg_patients[subgroups['male']['mask'].numpy()] # Numpy array
                subgroups['female']['task_agg_patients'] = task_agg_patients[subgroups['female']['mask'].numpy()] # Numpy array
                if args.task != 'los':
                    subgroups['male']['task_agg_pass'] = task_agg_pass[subgroups['male']['mask']] # Tensor
                    subgroups['male']['task_agg_labels'] = task_agg_labels[subgroups['male']['mask']] # Tensor
                    subgroups['male']['task_agg_chaos'] = task_agg_chaos[subgroups['male']['mask']] # Tensor
                    subgroups['male']['adverse_count'] = torch.sum(subgroups['male']['task_agg_labels'] == 1).item() # int
                    subgroups['female']['task_agg_pass'] = task_agg_pass[subgroups['female']['mask']] # Tensor
                    subgroups['female']['task_agg_labels'] = task_agg_labels[subgroups['female']['mask']] # Tensor
                    subgroups['female']['task_agg_chaos'] = task_agg_chaos[subgroups['female']['mask']] # Tensor
                    subgroups['female']['adverse_count'] = torch.sum(subgroups['female']['task_agg_labels'] == 1).item() # int

                # Covariates to be balanced
                balance_covariates = [cov for cov in ['age', 'morbidity', 'init_ews', 'insurance', 'status', 'race'] if cov in cluster['covariates']] 

            elif covariate == 'race':
                # Ethnicity subgroups
                # Create ethnicity subgroups with minimum acceptable statistical size
                ethnicity_subgroups, ethnicity_mapping = create_ethnicity_subgroups(
                    cluster['covariates']['race'], 
                    min_group_size=MIN_SIGNIFICANT_FIGURE
                )
                
                # Store in subgroups
                subgroups = {}
                
                for race_group_idx, (subgroup_name, subgroup_info) in enumerate(ethnicity_subgroups.items()):
                    if args.task != 'los':
                        subgroups[subgroup_name] = {
                            'mask': subgroup_info['mask'], # Tensor
                            'task_agg_pass': task_agg_pass[subgroup_info['mask']], # Tensor
                            'task_agg_labels': task_agg_labels[subgroup_info['mask']], # Tensor
                            'task_agg_chaos': task_agg_chaos[subgroup_info['mask']], # Tensor
                            'task_agg_patients': task_agg_patients[subgroup_info['mask'].numpy()], # numpy array
                            'codes': subgroup_info['codes'],  # Original ethnicity codes in this group (list)
                            'count': subgroup_info['count'], # int
                            'num_label': race_group_idx #int
                        }
                        subgroups[subgroup_name]['adverse_count'] = torch.sum(subgroups[subgroup_name]['task_agg_labels'] == 1).item() # int
                    else:
                        subgroups[subgroup_name] = {
                            'mask': subgroup_info['mask'], # Tensor
                            'codes': subgroup_info['codes'], # Original ethnicity codes in this group (list)
                            'task_agg_patients': task_agg_patients[subgroup_info['mask'].numpy()], # numpy array
                            'count': subgroup_info['count'], # int
                            'num_label': race_group_idx # int
                        }

                # Covariates to be balanced
                balance_covariates = [cov for cov in ['gender', 'age', 'init_ews', 'morbidity', 'insurance', 'status'] if cov in cluster['covariates']] 

            # Delete statistically insignificant subgroups
            subgroups = {
                k: v for k, v in subgroups.items()
                if v['count'] >= MIN_SIGNIFICANT_FIGURE and
                (args.task == 'los' or v['adverse_count'] >= MIN_SIGNIFICANT_POSITIVE)
            }

            # Create covariate array and balance covariates matrix for propensity
            covariate_array = []
            b_covariates = []
            max_count = 0
            group_with_max_count = None
            for subgroup in subgroups.keys():
                # Record majority subgroup
                if subgroups[subgroup]['count'] > max_count:
                    max_count = subgroups[subgroup]['count']
                    group_with_max_count = subgroup

                # Append subgroup share of covariate instances
                covariate_array.extend([subgroups[subgroup]['num_label']] * torch.sum(subgroups[subgroup]['mask']).item())

                # Append new balance covariates in standardized feature format
                b_covariates_columns = []
                for b_cov in balance_covariates:
                    # 1. Get the balance covariate array from the original tensor
                    b_cov_array = cluster['covariates'][b_cov][subgroups[subgroup]['mask']].numpy()

                    # 2. Standardize the balance covariate by normalization (if non-categorical) or one-hot encoding (if categorical)
                    if eval_dataset['metadata']['static_features']['info'][b_cov]['is_categorical']:
                        # np.eye creates an identity matrix; indexing it performs the encoding
                        num_classes = eval_dataset['metadata']['static_features']['info'][b_cov]['categ_max'] - eval_dataset['metadata']['static_features']['info'][b_cov]['categ_min'] + 1    
                        b_cov_array = b_cov_array.astype(int) # Convert to int for the identity indexing to work            
                        b_cov_array = np.eye(num_classes)[b_cov_array]
                    else:
                        # Normalize
                        b_cov_array = ((b_cov_array-np.mean(b_cov_array)) / np.std(b_cov_array)).reshape(-1, 1)
                    
                    # 3. Add to a stack list
                    b_covariates_columns.append(b_cov_array)

                # Final stack: result will be (N_unique_patient_stays, length of balance covariates)
                b_covariates.append(np.column_stack(b_covariates_columns))  

            # Stacking numpy arrays for propensity analysis
            covariate_array = np.array(covariate_array) 
            b_covariates = np.vstack(b_covariates)

            # Generate IPW weights
            ipw_result = generate_ipw_weights_multigroup(
                group_indicator=covariate_array,
                covariates=b_covariates,
                truncate_percentile=99
            )

            print(f"IPW weights generated for {ipw_result['n_patients']} patient admissions across {ipw_result['n_groups']} groups")
            #print(f"Group counts: {ipw_result['group_counts']}")
            #print(f"Group prevalences: {ipw_result['group_prevalences']}")
            #print(f"Truncation applied: {ipw_result['truncated']} (limit={ipw_result['truncation_limit']:.3f})")

            balance_result = check_covariate_balance_multigroup(
                group_indicator=covariate_array,
                covariates=b_covariates,
                covariate_names=balance_covariates,
                weights=ipw_result['weights']
            )

            #print("\nCovariate Balance (Pairwise):")
            #print(balance_result['summary_table'].to_string(index=False))
            print(f"Balanced after weighting (all |SMD| < 0.1): {balance_result['balanced']}")
         
            """
            # Create the array of balancing covariates for propensity calculation
            b_covariates_columns = []
            for b_cov in balance_covariates:
                # 1. Get the balance covariate array from the original tensor
                b_cov_array = cluster['covariates'][b_cov].numpy()

                # 2. Standardize the balance covariate by normalization (if non-categorical) or one-hot encoding (if categorical)
                if eval_dataset['metadata']['static_features']['info'][b_cov]['is_categorical']:
                    # np.eye creates an identity matrix; indexing it performs the encoding
                    num_classes = eval_dataset['metadata']['static_features']['info'][b_cov]['categ_max'] - eval_dataset['metadata']['static_features']['info'][b_cov]['categ_min'] + 1    
                    b_cov_array = b_cov_array.astype(int) # Convert to int for the identity indexing to work            
                    b_cov_array = np.eye(num_classes)[b_cov_array]
                else:
                    # Normalize
                    b_cov_array = ((b_cov_array-np.mean(b_cov_array)) / np.std(b_cov_array)).reshape(-1, 1)
                
                # 3. Add to a stack list
                b_covariates_columns.append(b_cov_array)

            # Final stack: result will be (N_unique_patients, length of balance covariates)
            b_covariates = np.column_stack(b_covariates_columns)

            # Generate IPW weights
            ipw_result = generate_ipw_weights_multigroup(
                group_indicator=covariate_array,
                covariates=b_covariates,
                truncate_percentile=99
            )

            print(f"IPW weights generated for {ipw_result['n_patients']} patients across {ipw_result['n_groups']} groups")
            print(f"Group counts: {ipw_result['group_counts']}")
            print(f"Group prevalences: {ipw_result['group_prevalences']}")
            print(f"Truncation applied: {ipw_result['truncated']} (limit={ipw_result['truncation_limit']:.3f})")

            # Check covariate balance for all pairs
            balance_result = check_covariate_balance_multigroup(
                group_indicator=covariate_array,
                covariates=b_covariates,
                covariate_names=balance_covariates,
                weights=ipw_result['weights']
            )

            #print("\nCovariate Balance (Pairwise):")
            #print(balance_result['summary_table'].to_string(index=False))
            print(f"Balanced after weighting (all |SMD| < 0.1): {balance_result['balanced']}")

            # Proceed with analysis only if there are at least two subgroups
            if len(subgroups.keys()) > 1:

                # Discrimination and calibration tasks    
                if args.task != 'los':
                    # Discrimination
                    print("\n" + "="*60)
                    print(f"{covariate.upper()} SUBGROUPS DISCRIMINATION RESULTS")
                    print("="*60)

                    # Individual subgroups statistics
                    for subgroup in subgroups.keys():
                        # Print which race codes belong to which subgroups in case of merging and ethnicity subgroup comparison
                        if covariate == 'race':
                            print(f"Majority group refers to ethnic groups {subgroups[group_with_max_count]['codes']} and current minority group refers to ethnic groups {subgroups[subgroup]['codes']}")

                        # Determine subgroup propensity weights
                        subgroup_weights_per_stay = ipw_result['weights'][subgroups[subgroup]['mask']]
                            
                        print(f'extracting discrimination metrics for {subgroup} group...')
                        subgroups[subgroup]['disc_metrics'] = compute_discrimination_metrics_with_rubin(
                            subgroups[subgroup]['task_agg_pass'], subgroups[subgroup]['task_agg_labels'], subgroups[subgroup]['task_agg_chaos'], subgroups[subgroup]['task_agg_patients'], weights=subgroup_weights_per_stay, n_subsamples=100
                        )

                    # Comparison of current subgroup with majority group
                    for subgroup in subgroups.keys():
                        subgroups[subgroup]['inter_group_disc_metrics'] = {}
                        for metric in subgroups[subgroup]['disc_metrics'].keys():
                            est_maj = subgroups[group_with_max_count]['disc_metrics'][metric]['estimate']
                            est_min = subgroups[subgroup]['disc_metrics'][metric]['estimate']
                            se_maj  = subgroups[group_with_max_count]['disc_metrics'][metric]['standard_error']
                            se_min  = subgroups[subgroup]['disc_metrics'][metric]['standard_error']
                            df_maj  = subgroups[group_with_max_count]['disc_metrics'][metric]['df']
                            df_min  = subgroups[subgroup]['disc_metrics'][metric]['df']

                            difference = est_maj - est_min
                            inter_se = np.sqrt(se_maj**2 + se_min**2)

                            # Satterthwaite approximation for combined degrees of freedom
                            if (se_maj**2 + se_min**2) > 0:
                                df_combined = (se_maj**2 + se_min**2)**2 / (
                                    (se_maj**2)**2 / (df_maj + 1e-8) +
                                    (se_min**2)**2 / (df_min + 1e-8)
                                )
                            else:
                                df_combined = min(df_maj, df_min)

                            t_crit = stats.t.ppf(0.975, df_combined)

                            subgroups[subgroup]['inter_group_disc_metrics'][metric] = {
                                    'mean': difference,
                                    'ci_lower': difference - t_crit * inter_se,
                                    'ci_upper': difference + t_crit * inter_se
                                }

                            ci_contains_zero = (subgroups[subgroup]['inter_group_disc_metrics'][metric]['ci_lower'] < 0) and (subgroups[subgroup]['inter_group_disc_metrics'][metric]['ci_upper'] > 0)
                            difference_status = "Not significant" if ci_contains_zero else "Significant"

                            # Print results
                            print(f"Difference in {covariate} between {group_with_max_count} and {subgroup} for {metric}: {subgroups[subgroup]['inter_group_disc_metrics'][metric]['mean']:.3f} "
                                f"(95% CI: {subgroups[subgroup]['inter_group_disc_metrics'][metric]['ci_lower']:.3f}–{subgroups[subgroup]['inter_group_disc_metrics'][metric]['ci_upper']:.3f}) "
                                f"Significance: {difference_status}")

                    # Calibration
                    print("\n" + "="*60)
                    print(f"{covariate.upper()} SUBGROUPS CALIBRATION RESULTS")
                    print("="*60)

                    # Individual subgroups
                    for subgroup in subgroups.keys():
                        # Print which race codes belong to which subgroups in case of merging and ethnicity subgroup comparison
                        if covariate == 'race':
                            print(f"Majority group refers to ethnic groups {subgroups[group_with_max_count]['codes']} and current minority group refers to ethnic groups {subgroups[subgroup]['codes']}")

                        # Determine subgroup propensity weights
                        subgroup_weights_per_stay = ipw_result['weights'][subgroups[subgroup]['mask']]

                        print(f'extracting calibration metrics for {subgroup} group...')

                        # Convert tensors to numpy
                        all_ids_np = sub_id_tensor.numpy()
                        all_preds_np = cluster['predictions'].numpy()
                        all_labels_np = cluster['labels'][task_key].numpy()
                        all_critical_np = cluster['critical'].numpy()

                        # Associated attributes
                        unique_subgroup_patients = subgroups[subgroup]['task_agg_patients'] # numpy array
                        associated_idx = np.isin(all_ids_np, unique_subgroup_patients) # numpy array
                        associated_patients = all_ids_np[associated_idx] # numpy array
                        associated_predictions = all_preds_np[associated_idx] # numpy array
                        associated_labels = all_labels_np[associated_idx] # numpy array
                        associated_criticality = all_critical_np[associated_idx] # numpy array
                        weight_df = pd.DataFrame({
                            'patient_id': unique_subgroup_patients,
                            'weight': subgroup_weights_per_stay
                        }) # Create DataFrame for lookup
                        pred_df = pd.DataFrame({
                            'patient_id': associated_patients
                        }) # Map weights to predictions
                        associated_weights = pred_df.merge(weight_df, on='patient_id', how='left')['weight'].values # Merge to get associated weights 
                        
                        subgroups[subgroup]['calib_metrics'] = evaluate_calibration(
                            labels=associated_labels,
                            predictions=associated_predictions,
                            patient_ids=associated_patients,  # Patient IDs for bootstrapping
                            weights=associated_weights,
                            n_bootstrap=10
                        )

                        # Plot calibration curve
                        plot_calibration_curve(subgroups[subgroup]['calib_metrics']['point_estimates'], 
                                            save_path=os.path.join(args.result_dir, args.dataset, f'subgroup_reliability_curve_{dataset_internal_marker}_{args.model}_{config['ID']}_{args.task}_{covariate}_{subgroup}.png'))

                    # Save results
                    for subgroup in subgroups.keys():
                        with open(os.path.join(args.result_dir, args.dataset, f'subgroup_{subgroup}_{args.model}_{config['ID']}_{args.task}_disc_calib.json'), 'w') as f:
                            subgroup_results = {
                                'count': subgroups[subgroup]['count'],
                                'disc_metrics': subgroups[subgroup]['disc_metrics'],
                                'inter_group_disc_metrics': subgroups[subgroup]['inter_group_disc_metrics'],
                                'calib_metrics': subgroups[subgroup]['calib_metrics']
                            }
                            if covariate == 'race':
                                subgroup_results['codes'] = subgroups[subgroup]['codes']
                            json.dump(subgroup_results, f, indent=2, default=convert_to_serializable)
                else:
                    # Regression
                    print("\n" + "="*60)
                    print(f"{covariate.upper()} SUBGROUPS REGRESSION RESULTS")
                    print("="*60)

                    # Individual subgroups
                    for subgroup in subgroups.keys():
                        # Print which race codes belong to which subgroups in case of merging and ethnicity subgroup comparison
                        if covariate == 'race':
                            print(f"Majority group refers to ethnic groups {subgroups[group_with_max_count]['codes']} and current minority group refers to ethnic groups {subgroups[subgroup]['codes']}")

                        # Determine subgroup propensity weights
                        subgroup_weights_per_stay = ipw_result['weights'][subgroups[subgroup]['mask']]

                        print(f'extracting regression metrics for {subgroup} group...')

                        # Convert tensors to numpy
                        all_ids_np = sub_id_tensor.numpy()
                        all_preds_np = cluster['predictions'].numpy()
                        all_labels_np = cluster['labels'][task_key].numpy()
                        all_critical_np = cluster['critical'].numpy()

                        # Associated attributes
                        unique_subgroup_patients = subgroups[subgroup]['task_agg_patients'] # numpy array
                        associated_idx = np.isin(all_ids_np, unique_subgroup_patients) # numpy array
                        associated_patients = all_ids_np[associated_idx] # numpy array
                        associated_predictions = all_preds_np[associated_idx] # numpy array
                        associated_labels = all_labels_np[associated_idx] # numpy array
                        associated_criticality = all_critical_np[associated_idx] # numpy array
                        weight_df = pd.DataFrame({
                            'patient_id': unique_subgroup_patients,
                            'weight': subgroup_weights_per_stay
                        }) # Create DataFrame for lookup
                        pred_df = pd.DataFrame({
                            'patient_id': associated_patients
                        }) # Map weights to predictions
                        associated_weights = pred_df.merge(weight_df, on='patient_id', how='left')['weight'].values # Merge to get associated weights
                        
                        subgroups[subgroup]['reg_metrics'] = compute_length_of_stay_metrics(predictions=associated_predictions, labels=associated_labels, patient_ids=associated_patients, weights=associated_weights)
                        print_length_of_stay_report(subgroups[subgroup]['reg_metrics'], cluster_name=subgroup)

                    # Comparison of current subgroup with majority group
                    for subgroup in subgroups.keys():
                        subgroups[subgroup]['inter_group_reg_metrics'] = {}
                        for metric in subgroups[subgroup]['reg_metrics']['bootstrap'].keys():
                            majority = subgroups[group_with_max_count]['reg_metrics']['bootstrap'][metric]
                            minority = subgroups[subgroup]['reg_metrics']['bootstrap'][metric]

                            mean_maj = majority['mean']
                            mean_min = minority['mean']
                            std_maj  = majority['std']
                            std_min  = minority['std']
                            ci_lo_maj = majority['ci_lower']
                            ci_lo_min = minority['ci_lower']
                            ci_hi_maj = majority['ci_upper']
                            ci_hi_min = minority['ci_upper']

                            difference = mean_maj - mean_min

                            # Convert each percentile CI back to an approximate SE
                            # (percentile CI is asymmetric, so average the two half-widths)
                            se_maj = (ci_hi_maj - ci_lo_maj) / (2 * 1.96)
                            se_min = (ci_hi_min - ci_lo_min) / (2 * 1.96)
                            inter_se = np.sqrt(se_maj**2 + se_min**2)


                            subgroups[subgroup]['inter_group_reg_metrics'][metric] = {
                                    'mean': difference,
                                    'ci_lower': difference - 1.96 * inter_se,
                                    'ci_upper': difference + 1.96 * inter_se
                            }

                            ci_contains_zero = (subgroups[subgroup]['inter_group_reg_metrics'][metric]['ci_lower'] < 0) and (subgroups[subgroup]['inter_group_reg_metrics'][metric]['ci_upper'] > 0)
                            difference_status = "Not significant" if ci_contains_zero else "Significant"

                            # Print results
                            print(f"Difference in {covariate} between {group_with_max_count} and {subgroup} for {metric}: {subgroups[subgroup]['inter_group_reg_metrics'][metric]['mean']:.3f} "
                                f"(95% CI: {subgroups[subgroup]['inter_group_reg_metrics'][metric]['ci_lower']:.3f}–{subgroups[subgroup]['inter_group_reg_metrics'][metric]['ci_upper']:.3f}) "
                                f"Significance: {difference_status}")

                    # Save results
                    for subgroup in subgroups.keys():
                        with open(os.path.join(args.result_dir, args.dataset, f'subgroup_{subgroup}_{args.model}_{config['ID']}_{args.task}_reg.json'), 'w') as f:
                            subgroup_results = {
                                'count': subgroups[subgroup]['count'],
                                'reg_metrics': subgroups[subgroup]['reg_metrics'],
                                'inter_group_reg_metrics': subgroups[subgroup]['inter_group_reg_metrics']
                            }
                            if covariate == 'race':
                                subgroup_results['codes'] = subgroups[subgroup]['codes']
                            json.dump(subgroup_results, f, indent=2, default=convert_to_serializable)
            else:
                print(f'{covariate} analysis is not possible because less than two subgroups have significant distributions.')
            """
if __name__ == '__main__':
    main()
# Slaider Model Evaluation

This directory contains the evaluation entry point and supporting utilities used to assess trained prognostic models in the **Slaider** project.

It sits one level above the model-specific training directories. The evaluator loads saved checkpoints, converts preprocessed task data to PyTorch format when necessary, verifies model-dataset compatibility, generates longitudinal predictions, and performs internal, external, temporal, calibration, regression, and subgroup analyses.

## Directory contents

| File | Purpose |
|---|---|
| `evaluate_model.py` | Command-line evaluation workflow. It loads a model, assembles the evaluation cohort, validates data compatibility, generates predictions, computes task-specific metrics, compares internal and external performance, and performs weighted subgroup analyses. |
| `util.py` | Shared postprocessing, inference, calibration, discrimination, regression, trajectory-analysis, bootstrapping, plotting, and inverse-probability-weighting utilities used by training and evaluation. |
| `<model directory>/` | Model-specific implementation and training code, such as the LSTM directory documented by its own README. |

## Position in the project

```text
Slaider model package/
├── evaluate_model.py
├── util.py
├── LSTM_scripts/
│   ├── model.py
│   ├── train_lstm.py
│   └── README.md
├── Torch Datasets/
├── Checkpoints/
├── Results/
└── README.md
```

The default paths also expect the separate preprocessing repository or directory at:

```text
../Slaider Preprocessor/Task Datasets/
```

The exact relative paths can be overridden through command-line arguments.

## Evaluation workflow

```text
Saved model checkpoint
          +
Slaider task dataset
          |
          v
Checkpoint loading
  - restore architecture and weights
  - read training metadata
  - identify internal or external evaluation
          |
          v
Dataset preparation
  - create .pt datasets if missing
  - combine required data splits
  - calculate evaluated-cohort statistics
          |
          v
Compatibility checks
  - task label
  - mortality definition
  - model feature availability
  - temporal sampling interval
          |
          v
Prediction generation
  - training-consistent encoding
  - training-statistic normalisation
  - sequential LSTM inference
          |
          v
Task-level evaluation
  - trajectory-level discrimination
  - calibration
  - remaining-LOS regression
          |
          v
External validation analyses
  - internal vs external comparison
  - age, gender and ethnicity subgroups
  - inverse-probability weighting
          |
          v
JSON reports and calibration plots
```

## Supported tasks

The current evaluator explicitly supports:

| Task | Label | Evaluation type |
|---|---|---|
| `mortality` | `y_m` | Longitudinal binary classification, trajectory-level discrimination, rejection/chaos assessment, and probability calibration. |
| `los` | `y_los` | Remaining length-of-stay regression at each prediction point. |

The loaded checkpoint must include the task configuration and model metadata generated during training.

## Internal and external evaluation

The evaluator determines whether a dataset is internal by comparing the requested dataset name with the training dataset recorded in the checkpoint metadata.

### Internal evaluation

For the model's training-domain dataset, evaluation uses:

```text
test.pt
```

### External evaluation

For another dataset, evaluation combines:

```text
train.pt
val.pt
test.pt
```

This produces an overall external cohort rather than evaluating only the external test partition. External evaluation additionally enables internal-versus-external comparisons and subgroup analyses.

## Compatibility checks

Before inference, the evaluator verifies that:

1. the requested task is represented in the evaluation dataset;
2. the mortality definition matches the checkpoint configuration;
3. all features required by the trained model are available; and
4. the evaluation dataset uses the same sampling interval as the training data.

Evaluation stops with an explicit error if any of these checks fail. This prevents incompatible feature sets, temporal resolutions, or mortality outcomes from being compared silently.

## Statistical eligibility thresholds

The main cohort is evaluated only when it contains at least:

```text
2,000 patients
```

For classification, it must also contain at least:

```text
200 positive admissions
```

The same thresholds are applied when deciding whether external age, gender, or ethnicity subgroups are large enough for comparative analysis.

These thresholds are implementation rules in the current evaluation code, not universal requirements for clinical model validation. Change them only with a documented statistical justification.

## Classification evaluation

### Trajectory-level discrimination

Mortality evaluation considers the behaviour of predictions across an admission rather than reducing each stay to a single probability.

The workflow assesses:

- agreement with the trained decision threshold during clinically critical periods;
- consistency of non-critical predictions;
- sustained high-risk predictions in survival trajectories; and
- chaotic or unreliable prediction trajectories.

For stays shorter than 24 hours, the entire trajectory is treated as critical. For longer stays, the final 24 hours are treated as the critical period.

A soft-threshold decision requires at least 80% of predictions to fall on the correct side of the threshold by default, while allowing limited deviation according to the strength of the correctly classified predictions.

### Chaos detection

Prediction trajectories are marked as chaotic when either:

- lag-1 autocorrelation is below `0.3`; or
- a 24-hour sliding window contains more than three substantial directional changes, where a substantial change has magnitude at least `0.3`.

Chaotic stays contribute to the reported rejection rate and are separated from conventional false-positive and false-negative interpretation.

### Discrimination metrics

The evaluator reports:

- sensitivity;
- specificity;
- precision; and
- rejection rate.

To account for repeated admissions by the same patient, one admission per patient is repeatedly sampled and the resulting estimates are combined using Rubin-style within/between-subsample variance calculations. The default analysis uses 100 subsamples.

## Calibration evaluation

Classification calibration is evaluated for:

1. the entire cohort;
2. non-critical prediction periods; and
3. critical prediction periods.

The reported measures include:

- Brier score;
- expected calibration error (ECE);
- maximum calibration error (MCE);
- weighted calibration RMSE;
- calibration slope and intercept;
- Hosmer-Lemeshow statistic and p-value;
- Spiegelhalter z-statistic and p-value; and
- reliability-curve bin estimates with confidence intervals.

Confidence intervals are produced using patient-level bootstrap resampling. The evaluation script currently requests 100 bootstrap repetitions for its calibration analyses, although the utility functions support configurable larger values.

Calibration plots are exported as both high-resolution PNG and PDF files.

## Length-of-stay evaluation

For `los`, the evaluator computes prediction-level remaining-length-of-stay metrics using patient-level bootstrap confidence intervals.

The metrics include:

- mean signed error;
- mean absolute error (MAE);
- root mean squared error (RMSE);
- mean absolute percentage error (MAPE);
- proportion predicted within 24 hours;
- proportion predicted at least 24 hours early; and
- proportion predicted at least 24 hours late.

The sign convention in `util.py` is:

```text
error = prediction - observed remaining LOS
```

Therefore:

- a negative mean signed error indicates systematic overprediction of stay duration; and
- a positive mean signed error indicates systematic underprediction.

The evaluator additionally stratifies results by:

| Stratum | Definition |
|---|---|
| Short stay | Total sampled duration `<= 24` hours. |
| Medium stay | Total sampled duration `> 24` and `< 72` hours. |
| Long stay | Total sampled duration `>= 72` hours. |
| Early prediction | More than 72 hours remain. |
| Late prediction | At most 72 hours remain. |

A stratum is reported only when it contains at least 2,000 unique patients under the current implementation.

## Internal-versus-external comparison

When evaluating an external dataset, the script searches the internal dataset's result directory for matching results from the same model ID and task.

It then computes internal-minus-external differences for:

### Classification

```text
sensitivity
specificity
rejection rate
precision
```

Classification differences use the stored standard errors and a Satterthwaite approximation for the combined degrees of freedom.

### Length of stay

```text
mean signed error
MAE
RMSE
MAPE
within-24-hour proportion
early-by-24-hours proportion
late-by-24-hours proportion
```

Regression differences use approximate standard errors recovered from the internal and external percentile bootstrap confidence intervals.

Run the internal evaluation before the external evaluation if inter-cluster comparisons are required.

## Subgroup evaluation

Subgroup analysis is performed only for external datasets and considers:

- age: `<65` versus `>=65`;
- gender: female versus male according to preprocessing codes; and
- ethnicity/race categories, with small categories merged where necessary.

Before comparing groups, the evaluator creates stabilised inverse probability weights using binary or multinomial logistic regression. Weights are truncated at the 99th percentile and normalised within each group.

Covariate balance is assessed using pairwise standardised mean differences. The implementation considers the covariates balanced when all absolute SMD values are below:

```text
0.1
```

Available covariates such as age, gender, race, morbidity, initial early-warning score, insurance, and status are used as balancing variables, excluding the characteristic defining the subgroup itself.

Weighted discrimination, calibration, or regression metrics are then calculated for each eligible subgroup and compared with the largest subgroup.

## Requirements

The scripts require Python 3 and use:

```text
torch
numpy
pandas
scipy
scikit-learn
statsmodels
matplotlib
tqdm
```

Install the main dependencies with:

```bash
pip install torch numpy pandas scipy scikit-learn statsmodels matplotlib tqdm
```

For GPU inference, install the PyTorch build appropriate for the available CUDA version. Inference uses CUDA when available and otherwise falls back to the CPU.

## Command-line usage

```bash
python evaluate_model.py MODEL TASK DATASET [OPTIONS]
```

### Positional arguments

| Argument | Description |
|---|---|
| `MODEL` | Model identifier used to locate the checkpoint, for example `lstm`. |
| `TASK` | Evaluation task, currently `mortality` or `los`. |
| `DATASET` | Dataset to evaluate, for example `CAPAI` or `MIMIC4`. |

### Optional paths

| Option | Default purpose |
|---|---|
| `--pre_dataset_dir` | Directory containing preprocessed task CSV datasets. |
| `--post_dataset_dir` | Directory containing or receiving the `.pt` datasets. |
| `--checkpoint_dir` | Directory containing trained `.pth` checkpoints. |
| `--result_dir` | Directory receiving evaluation outputs. |

## Examples

### Internal mortality evaluation

If the LSTM was trained on CAP-AI:

```bash
python evaluate_model.py lstm mortality CAPAI
```

### External mortality evaluation

To evaluate the same checkpoint on MIMIC-IV:

```bash
python evaluate_model.py lstm mortality MIMIC4
```

Run the internal CAP-AI evaluation first if the external report should include CAP-AI-versus-MIMIC-IV differences.

### Length-of-stay evaluation

```bash
python evaluate_model.py lstm los CAPAI
```

### Explicit directory configuration

```bash
python evaluate_model.py lstm mortality MIMIC4 \
    --pre_dataset_dir "/path/to/Slaider Preprocessor/Task Datasets" \
    --post_dataset_dir "/path/to/Torch Datasets" \
    --checkpoint_dir "/path/to/Checkpoints" \
    --result_dir "/path/to/Results"
```

## Checkpoint selection

The evaluator searches `--checkpoint_dir` for the first `.pth` filename containing both the requested model and task strings.

For example:

```text
MODEL = lstm
TASK = mortality
```

matches a filename such as:

```text
lstm_mortality.pth
```

If multiple filenames match, directory order determines which checkpoint is selected. Keep only the intended model in the checkpoint directory or use unique, unambiguous filenames.

## Dataset conversion and caching

The evaluator checks whether the required PyTorch files already exist under:

```text
Torch Datasets/<DATASET>/
```

If they are missing, `postprocess_to_torch_format` constructs them from the task CSV files. The conversion stores:

- static and dynamic features;
- mortality and remaining-LOS labels;
- episode order and identifiers;
- subject identifiers;
- feature descriptions and statistics;
- sampling interval;
- dataset name; and
- mortality-definition metadata.

Existing `.pt` files are reused. Delete or version them when task CSVs, mortality definitions, sampling intervals, features, or postprocessing logic change.

## Output files

Results are written under:

```text
Results/<DATASET>/
```

Filenames include the internal/external marker, model name, checkpoint ID, and task where applicable.

Typical outputs include:

```text
evaluated_dataset_stats_<scope>_<model>_<ID>_<task>.json
discrimination_<scope>_<model>_<ID>_<task>.json
calibration_<scope>_<model>_<ID>_<task>_criticality_<band>.json
calibration_curve_<scope>_<model>_<ID>_<task>_criticality_<band>.png
calibration_curve_<scope>_<model>_<ID>_<task>_criticality_<band>.pdf
regression_<scope>_<model>_<ID>_<task>.json
subgroup_<group>_<model>_<ID>_<task>_disc_calib.json
subgroup_<group>_<model>_<ID>_<task>_reg.json
```

The evaluated-cohort statistics describe the records that remain after task construction and filtering, rather than simply repeating preprocessing totals.

## Recommended execution order

For a model trained on CAP-AI and externally assessed on MIMIC-IV:

```bash
# 1. Evaluate on the internal test set
python evaluate_model.py lstm mortality CAPAI

# 2. Evaluate on the external cohort
python evaluate_model.py lstm mortality MIMIC4
```

Repeat the same order for `los` if length-of-stay evaluation is required. The external run can then append inter-cluster comparisons using the previously saved internal results.

## Reproducibility

Record the following for each evaluation:

- checkpoint filename and embedded ID;
- training and evaluation dataset versions;
- task and mortality definition;
- feature set and sampling interval;
- preprocessing and evaluation code revisions;
- eligibility thresholds;
- bootstrap/subsampling counts and random seeds;
- critical-period and chaos-detection rules;
- subgroup definitions and IPW truncation threshold; and
- Python and dependency versions.

Some helper functions set fixed bootstrap seeds, while Rubin-style subsampling uses NumPy random selection without an explicit local seed. Exact repeatability therefore requires setting a global NumPy seed or updating the function to accept one.

## Important implementation notes

- Internal evaluation must precede external evaluation for automatic internal-versus-external comparisons.
- Evaluation requires task, feature, outcome-definition, and sample-time compatibility.
- Existing `.pt` datasets can become stale after preprocessing changes.
- Multiple matching checkpoints can make model selection ambiguous.
- Subgroup analyses are skipped unless at least two groups meet the sample-size and positive-outcome requirements.
- The current demographic subgroup codes rely on the encodings created during preprocessing.
- Calibration models and tests may fail on degenerate samples with insufficient outcome variation.
- MAPE can become unstable when observed remaining LOS approaches zero, despite the small numerical offset used in the denominator.
- The statistical thresholds and trajectory rules are Slaider-specific implementation choices and should be justified before use in another study.

## Data governance

The evaluator does not require raw clinical tables, but the postprocessed `.pt` datasets, identifiers, per-episode predictions, and subgroup reports remain derived clinical-data artifacts. Store them in approved locations and do not commit them to public version control.

A suitable `.gitignore` section is:

```gitignore
Torch Datasets/
Checkpoints/
Results/
```

## Project

**Slaider**  
School of Computing and Mathematical Sciences  
University of Leicester

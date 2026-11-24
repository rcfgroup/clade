# Slaider Training and Evaluation Shell Scripts

This directory contains shell wrappers for training and evaluating the **LSTM** benchmark used in the Slaider project.

The scripts provide short command-line interfaces around the Python training and evaluation programs. They are intended to be run from the project root after the clinical datasets have been preprocessed and converted into the required task-dataset structure.

## Directory contents

| Script | Purpose |
|---|---|
| `train_lstm.sh` | Trains an LSTM model on CAP-AI for a selected task and mortality definition. |
| `evaluate_lstm.sh` | Evaluates a trained LSTM checkpoint for a selected task and dataset. |

## Requirements

Before using these scripts, ensure that:

- Bash is available;
- Python 3 and the project dependencies are installed;
- the scripts are run from the project root;
- the `pipeline/` package is present;
- CAP-AI and/or MIMIC-IV task datasets have already been generated;
- the required PyTorch datasets can be created or already exist; and
- a trained checkpoint exists before evaluation.

The model code uses packages including:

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

## Expected project structure

```text
project-root/
├── pipeline/
│   ├── evaluate_model.py
│   ├── util.py
│   └── LSTM_scripts/
│       ├── model.py
│       └── train_lstm.py
├── Torch Datasets/
├── Checkpoints/
├── Results/
├── shell_scripts/
│   ├── train_lstm.sh
│   ├── evaluate_lstm.sh
│   └── README.md
└── Slaider Preprocessor/
    └── Task Datasets/
        ├── CAPAI/
        └── MIMIC4/
```

The shell scripts use project-relative paths, so running them from another directory may prevent Python from locating the expected modules or datasets.

## Make the scripts executable

```bash
chmod +x shell_scripts/train_lstm.sh
chmod +x shell_scripts/evaluate_lstm.sh
```

They can also be run explicitly with `bash`, in which case executable permissions are not required.

## Train an LSTM model

### Syntax

```bash
bash shell_scripts/train_lstm.sh TASK POST
```

### Arguments

| Argument | Description |
|---|---|
| `TASK` | Prognostic task to train, such as `mortality` or `los`. |
| `POST` | Whether to use the 30-day post-discharge mortality definition: `y` or `n`. |

### Examples

Train the CAP-AI mortality model using mortality up to 30 days after discharge:

```bash
bash shell_scripts/train_lstm.sh mortality y
```

Train using in-hospital mortality only:

```bash
bash shell_scripts/train_lstm.sh mortality n
```

Train a remaining length-of-stay model:

```bash
bash shell_scripts/train_lstm.sh los n
```

### Fixed training settings

The supplied script trains using:

```text
Dataset: CAPAI
Maximum sequence length: 240 hours
```

A maximum length of 240 hourly samples corresponds to 10 days. This must be consistent with the preprocessing configuration and the longest eligible episode.

The script passes the selected task and post-discharge mortality option to the Python training entry point and prints a completion message when the command finishes.

## Evaluate an LSTM model

### Intended syntax

```bash
bash shell_scripts/evaluate_lstm.sh TASK DATASET
```

### Arguments

| Argument | Description |
|---|---|
| `TASK` | Task represented by the trained checkpoint, such as `mortality` or `los`. |
| `DATASET` | Dataset to evaluate, such as `CAPAI` or `MIMIC4`. |

### Examples

Evaluate mortality performance on the internal CAP-AI test set:

```bash
bash shell_scripts/evaluate_lstm.sh mortality CAPAI
```

Evaluate the CAP-AI-trained mortality model externally on MIMIC-IV:

```bash
bash shell_scripts/evaluate_lstm.sh mortality MIMIC4
```

Evaluate remaining length-of-stay performance:

```bash
bash shell_scripts/evaluate_lstm.sh los CAPAI
```

## Recommended evaluation order

For external validation, first evaluate the model on its internal dataset and then on the external dataset:

```bash
bash shell_scripts/evaluate_lstm.sh mortality CAPAI
bash shell_scripts/evaluate_lstm.sh mortality MIMIC4
```

This order allows the Python evaluation workflow to find the internal result files when calculating internal-versus-external performance differences.

## Important command-line compatibility note

The supplied shell scripts use named options such as:

```bash
--dataset CAPAI
--max_seq_length 240
--model lstm
--task mortality
```

However, the previously reviewed Python entry points define their main identifiers as positional arguments:

```bash
python pipeline/LSTM_scripts/train_lstm.py DATASET MAX_HR --task TASK --post POST
python pipeline/evaluate_model.py MODEL TASK DATASET
```

If those Python interfaces have not been changed, update the shell commands as shown below.

### Recommended `train_lstm.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <task> <post_mortality:y|n>"
    exit 1
fi

TASK="$1"
POST="$2"

if [ "$POST" != "y" ] && [ "$POST" != "n" ]; then
    echo "Error: post_mortality must be 'y' or 'n'."
    exit 1
fi

echo "Starting LSTM training for task: $TASK..."

python pipeline/LSTM_scripts/train_lstm.py \
    CAPAI \
    240 \
    --task "$TASK" \
    --post "$POST"

echo "Training complete!"
```

### Recommended `evaluate_lstm.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <task> <dataset>"
    exit 1
fi

TASK="$1"
DATASET="$2"

echo "Starting LSTM evaluation for task: $TASK on dataset $DATASET..."

python pipeline/evaluate_model.py \
    lstm \
    "$TASK" \
    "$DATASET"

echo "Evaluation complete!"
```

These versions also add argument validation and stop immediately when a command fails.

## Outputs

### Training

Training produces a task-specific checkpoint under the project's checkpoint directory, typically:

```text
Checkpoints/lstm_<task>.pth
```

For example:

```text
Checkpoints/lstm_mortality.pth
Checkpoints/lstm_los.pth
```

If a checkpoint for the same task already exists, it may be overwritten. Rename or archive important checkpoints before retraining.

### Evaluation

Evaluation results are written under:

```text
Results/<DATASET>/
```

Depending on the task and evaluation scope, outputs may include:

- evaluated-cohort statistics;
- discrimination metrics;
- calibration metrics;
- calibration curves in PNG and PDF formats;
- remaining-length-of-stay regression metrics;
- internal-versus-external comparisons; and
- subgroup evaluation reports.

## Suggested usage sequence

A complete mortality workflow is:

```bash
# 1. Train on CAP-AI
bash shell_scripts/train_lstm.sh mortality y

# 2. Evaluate internally
bash shell_scripts/evaluate_lstm.sh mortality CAPAI

# 3. Evaluate externally
bash shell_scripts/evaluate_lstm.sh mortality MIMIC4
```

For length of stay:

```bash
# 1. Train the LOS model
bash shell_scripts/train_lstm.sh los n

# 2. Evaluate internally
bash shell_scripts/evaluate_lstm.sh los CAPAI

# 3. Evaluate externally
bash shell_scripts/evaluate_lstm.sh los MIMIC4
```

## Reproducibility

Record the following for each run:

- code commit;
- training and evaluation datasets;
- mortality definition;
- task;
- maximum sequence length;
- checkpoint filename and model ID;
- Python and PyTorch versions;
- preprocessing configuration; and
- changes made to the shell scripts or default paths.

The shell scripts do not themselves configure random seeds or the software environment. Reproducibility depends on the underlying Python code and the environment from which the scripts are launched.

## Data governance

The scripts operate on derived clinical datasets and trained models. Do not commit generated task datasets, PyTorch datasets, checkpoints, or results containing identifiers to public source control.

Recommended `.gitignore` entries include:

```gitignore
Torch Datasets/
Checkpoints/
Results/
```

## Project

**Slaider**  
School of Computing and Mathematical Sciences  
University of Leicester

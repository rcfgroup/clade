# Slaider LSTM Training

This directory contains the LSTM model definition and training entry point used for pneumonia prognostic modelling in the **Slaider** project.

The workflow converts preprocessed CSV task datasets into serialised PyTorch datasets when needed, constructs longitudinal samples from static and dynamic electronic health record features, trains an LSTM model, selects the best validation checkpoint, and saves the trained weights together with the metadata required for later evaluation.

## Directory contents

| File | Purpose |
|---|---|
| `model.py` | Defines the LSTM architecture, PyTorch dataset and collation logic, feature postprocessing, training/validation loop, threshold selection, early stopping, and checkpoint generation. |
| `train_lstm.py` | Command-line entry point that locates the preprocessed task data, creates PyTorch datasets if absent, selects model features, and launches training. |

## Workflow

```text
Slaider Preprocessor task CSVs
            |
            v
postprocess_to_torch_format
  - read train/validation task files
  - encode categorical features
  - retain feature metadata/statistics
  - save train.pt and val.pt
            |
            v
LSTM_Dataset
  - combine static and dynamic features
  - construct cumulative sequences
  - pad sequences to max_hr
            |
            v
LSTM training
  - weighted classification or LOS regression
  - validation after each epoch
  - early stopping
  - retain best model state
            |
            v
Checkpoint
  - model weights
  - feature metadata
  - training history
  - task configuration
  - classification threshold, where applicable
```

## Supported tasks

The training code supports the following task identifiers:

| Task | Label | Objective |
|---|---|---|
| `mortality` | `y_m` | Binary mortality classification. |
| `deterioration` | `y_d` | Binary deterioration classification. |
| `los` | `y_los` | Remaining length-of-stay regression. |

Classification tasks use `BCEWithLogitsLoss` with a positive-class weight derived from the training labels. Length-of-stay modelling uses `SmoothL1Loss`.

The command-line interface also accepts `--post`, which is passed to the task-dataset conversion utility to control whether 30-day post-discharge mortality is considered during postprocessing.

## Input features

The default feature set is defined in `train_lstm.py`.

### Static features

```text
age
gender
race
prev_admit
```

### Dynamic features

```text
Respiratory rate
Heart Rate
Systolic blood pressure
Diastolic blood pressure
Pulse blood pressure
Temperature
Oxygen saturation
```

Categorical variables are one-hot encoded. Continuous variables are normalised using the feature descriptions and statistics stored with the training dataset.

## Sequence construction

`LSTM_Dataset` combines static and dynamic information into model inputs.

For every sequence:

1. the static feature vector for the admission or episode is repeated across time;
2. the repeated static features are concatenated with the clinical measurements at each time point;
3. the available history is retained up to the current prediction point;
4. the sequence is padded with zeros to the configured maximum length; and
5. the original sequence length is retained so padded values can be excluded through PyTorch sequence packing.

The default training mode is `per_sample`. In this mode, each time point becomes a separate training instance containing all measurements from the start of its episode through the current time. The underlying dataset class also supports a `per_episode`-style mode in which one complete sequence is returned per episode.

An episode longer than `max_hr` is not silently truncated. The dataset raises an error and asks the user to verify the preprocessing configuration or increase the maximum sequence length.

## Model architecture

The default LSTM configuration is:

| Parameter | Value |
|---|---:|
| Hidden dimension | 256 |
| LSTM layers | 3 |
| Dropout | 0.5 |
| Output dimension | 1 |
| Batch-first input | Yes |

The model uses:

- Xavier uniform initialisation for input-to-hidden and fully connected weights;
- orthogonal initialisation for recurrent hidden-to-hidden weights;
- zero initialisation for biases;
- packed padded sequences to avoid processing padding; and
- the final hidden state of the last LSTM layer as the episode representation.

The output layer returns raw logits for classification and an untransformed continuous value for regression. Sigmoid conversion for classification is applied during validation or downstream inference rather than inside the model's forward method.

## Training configuration

The current training routine uses:

| Setting | Value |
|---|---:|
| Batch size | 64 |
| Maximum epochs | 50 |
| Optimiser | Adam |
| Learning rate | 0.0001 |
| Weight decay | 0.01 |
| Gradient clipping | Maximum norm of 1.0 |
| Early-stopping patience | 5 epochs |
| Earliest stopping point | After epoch 10 |
| DataLoader workers | 4 |

The best model is selected using validation loss. Training and validation losses are retained in the checkpoint metadata.

For classification, the decision threshold is selected on the validation predictions using the maximum Youden index. The corresponding sensitivity and specificity are printed when validation performance improves, and the selected threshold is stored in the checkpoint metadata.

## Requirements

The scripts require Python 3 and the following external packages:

```text
torch
scikit-learn
```

The broader project utilities generally also require:

```text
numpy
pandas
tqdm
```

Install the main dependencies with:

```bash
pip install torch scikit-learn numpy pandas tqdm
```

For GPU training, install the PyTorch build appropriate for the available CUDA version by following the official PyTorch installation instructions. The code automatically uses CUDA when available and otherwise falls back to the CPU.

## Expected project structure

The entry-point script derives data and output paths relative to its own location. It assumes a broader repository layout containing:

```text
project-root/
├── Slaider Preprocessor/
│   └── Task Datasets/
│       ├── CAPAI/
│       └── MIMIC4/
│
├── Torch Datasets/
│   ├── CAPAI/
│   │   ├── train.pt
│   │   └── val.pt
│   └── MIMIC4/
│       ├── train.pt
│       └── val.pt
│
├── Checkpoints/
│   ├── lstm_mortality.pth
│   ├── lstm_deterioration.pth
│   └── lstm_los.pth
│
└── <training package>/
    ├── model.py
    ├── train_lstm.py
    └── util.py
```

The exact relative placement matters because `train_lstm.py` constructs the task-dataset and PyTorch-dataset paths by walking up from its own file location.

## Usage

Run the training entry point from an environment in which the local `util.py` and `model.py` imports can be resolved.

### Command syntax

```bash
python train_lstm.py DATASET MAX_HR \
    [--task {mortality,deterioration,los}] \
    [--post {y,n}]
```

### Arguments

| Argument | Required | Default | Description |
|---|---:|---:|---|
| `dataset` | Yes | None | Dataset directory name, such as `CAPAI` or `MIMIC4`. |
| `max_hr` | Yes | None | Maximum permitted sequence length in hours. |
| `--task` | No | `mortality` | Prognostic task: `mortality`, `deterioration`, or `los`. |
| `--post` | No | `y` | Whether post-discharge mortality should be considered during CSV-to-PyTorch conversion. |

### Mortality model on CAP-AI

```bash
python train_lstm.py CAPAI 240 \
    --task mortality \
    --post y
```

### Mortality model on MIMIC-IV

```bash
python train_lstm.py MIMIC4 240 \
    --task mortality \
    --post y
```

### Length-of-stay model

```bash
python train_lstm.py MIMIC4 240 \
    --task los \
    --post n
```

Here, `240` represents a maximum sequence length of 240 hours, corresponding to 10 days when the data are sampled hourly. The value should match the maximum episode duration and time resolution produced by the preprocessing pipeline.

## PyTorch dataset generation

Before training, `train_lstm.py` checks for:

```text
Torch Datasets/<DATASET>/train.pt
Torch Datasets/<DATASET>/val.pt
```

If both files exist, they are reused. If either is missing, the script reads the corresponding task dataset from:

```text
Slaider Preprocessor/Task Datasets/<DATASET>/
```

and calls `postprocess_to_torch_format` to create the PyTorch datasets.

This means that changes to the task CSVs, feature definitions, post-discharge mortality setting, or postprocessing logic are **not automatically reflected** when existing `.pt` files are present. Delete or version the relevant `train.pt` and `val.pt` files before retraining if those inputs have changed.

## Checkpoints

Trained checkpoints are saved under:

```text
Checkpoints/
```

using a task-specific filename:

```text
lstm_<task>.pth
```

For example:

```text
lstm_mortality.pth
lstm_deterioration.pth
lstm_los.pth
```

Each checkpoint contains:

```python
{
    "model_state_dict": ...,  # trained model parameters
    "model_metadata": ...,    # features, statistics and training history
    "config": {
        "task": ...,          # mortality, deterioration or los
        "mode": ...,          # sequence construction mode
        "ID": ...             # randomly generated run identifier
    }
}
```

Classification checkpoints additionally store the validation-derived decision threshold under `model_metadata["tau"]`.

> Running the same task again writes to the same `lstm_<task>.pth` path and can overwrite an earlier checkpoint. Archive or rename important runs before retraining.

## Reproducibility considerations

For reproducible experiments, record or control:

- the Slaider Preprocessor and training-code commits;
- the CAP-AI or MIMIC-IV dataset version;
- patient-level train/validation/test allocations;
- the generated `.pt` datasets;
- selected static and dynamic features;
- maximum sequence length;
- model and optimiser hyperparameters;
- Python, PyTorch, CUDA, and scikit-learn versions; and
- random seeds for Python, NumPy, PyTorch, CUDA, and DataLoader workers.

The checkpoint receives a random identifier, but the current training scripts do not set global training seeds. Exact repeatability therefore requires adding explicit deterministic seeding before dataset loading and model initialisation.

## Important implementation notes

- Input data must contain the feature names selected in `train_lstm.py` and the metadata required for categorical encoding and continuous normalisation.
- The episode-order tensor is expected to align with the rows of the dynamic features and labels.
- Episode orders are assumed to map consistently to rows in the static-feature tensor.
- Classification labels must include positive examples because the positive-class weight divides the number of negative labels by the number of positive labels.
- `max_hr` must be at least as large as the longest generated sequence.
- Validation data are transformed using the feature descriptions and statistics stored with the training dataset.
- Check the task name carefully. Unsupported task strings do not map to a label key.

## Research-code status

This is research code developed for the Slaider pneumonia prognostic modelling workflow. The architecture, feature selection, outcome definitions, threshold selection, and relative directory assumptions are project-specific. Review and validate them before applying the code to a different cohort, dataset structure, sampling interval, or clinical prediction task.

## Project

**Slaider**  
School of Computing and Mathematical Sciences  
University of Leicester

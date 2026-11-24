# Torch Datasets

This directory stores the serialised **PyTorch datasets** used by the Slaider model-training and evaluation pipelines.

The files in this directory are generated from the model-ready CSV files produced by **Slaider Preprocessor**. They are intermediate, machine-readable artifacts that reduce repeated parsing and ensure that training and evaluation use the same feature representation, labels, metadata, and temporal structure.

> **Important:** The generated `.pt` files are not included in the repository. Users must first obtain and preprocess the authorised clinical datasets, then run the Slaider postprocessing or training workflow to create them locally.

## Expected directory structure

```text
Torch Datasets/
├── CAPAI/
│   ├── train.pt
│   ├── val.pt
│   └── test.pt
├── MIMIC4/
│   ├── train.pt
│   ├── val.pt
│   └── test.pt
└── README.md
```

A dataset directory is created when the corresponding CSV task data are converted to PyTorch format.

## Source data

The `.pt` files are generated from task datasets stored under:

```text
Slaider Preprocessor/
└── Task Datasets/
    ├── CAPAI/
    │   ├── train/
    │   ├── test/
    │   ├── train_listfile.csv
    │   ├── val_listfile.csv
    │   └── test_listfile.csv
    └── MIMIC4/
        ├── train/
        ├── test/
        ├── train_listfile.csv
        ├── val_listfile.csv
        └── test_listfile.csv
```

The exact task-dataset layout is defined by the Slaider preprocessing pipeline.

## Dataset partitions

| File | Purpose |
|---|---|
| `train.pt` | Training samples and training-derived feature metadata. |
| `val.pt` | Validation samples used for model selection, early stopping, and classification-threshold estimation. |
| `test.pt` | Held-out samples used for internal evaluation. |

For external evaluation, the evaluation workflow may combine the external dataset's `train.pt`, `val.pt`, and `test.pt` files to represent the complete eligible external cohort.

## Contents of a `.pt` file

The serialised files contain the tensors and metadata needed by the Slaider model code. Depending on the dataset and task configuration, these can include:

- static patient or admission features;
- dynamic longitudinal clinical features;
- mortality labels;
- remaining length-of-stay labels;
- episode or admission order;
- subject identifiers;
- hospital- and ICU-stay identifiers where available;
- feature names and descriptions;
- categorical feature definitions;
- continuous-feature summary statistics;
- temporal sampling interval;
- dataset name; and
- mortality-definition metadata.

Training-derived feature descriptions and statistics are reused to transform validation and evaluation data consistently.

## Default model features

The current LSTM training workflow uses the following default features.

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

Categorical variables are encoded, while continuous variables are normalised using the metadata generated during postprocessing.

## Generating the datasets

The PyTorch datasets are generated automatically when training or evaluation is launched and the required `.pt` files do not already exist.

### During training

For example:

```bash
python pipeline/LSTM_scripts/train_lstm.py \
    CAPAI \
    240 \
    --task mortality \
    --post y
```

If `Torch Datasets/CAPAI/train.pt` or `val.pt` is missing, the training entry point converts the CAP-AI task CSV files before fitting the model.

### During evaluation

For example:

```bash
python pipeline/evaluate_model.py \
    lstm \
    mortality \
    MIMIC4
```

If the required MIMIC-IV `.pt` files are missing, the evaluation workflow creates them from the corresponding task dataset before inference.

The same workflows can be launched through the repository's shell scripts.

## Mortality definitions

Dataset generation records whether mortality is defined using:

- in-hospital mortality only; or
- mortality including the configured 30-day post-discharge outcome.

This setting must agree with the checkpoint used for evaluation. The evaluation pipeline performs a compatibility check and stops if the dataset and model mortality definitions differ.

## Temporal sampling

The `.pt` metadata records the sampling interval used for the longitudinal time series. The evaluation dataset must use the same interval as the model's training dataset.

For example, when the preprocessing pipeline creates hourly observations, a sequence length of `240` represents a maximum of 10 days:

```text
240 hours / 24 hours per day = 10 days
```

The training and evaluation code checks temporal compatibility to prevent models from being applied silently to data sampled at a different interval.

## Regenerating stale datasets

Existing `.pt` files are reused automatically. They are not regenerated merely because the source CSV files or preprocessing code have changed.

Delete the affected files and rerun training or evaluation whenever any of the following changes:

- source task CSV files;
- train, validation, or test allocations;
- feature names or selected variables;
- categorical encodings;
- continuous-feature normalisation;
- sampling interval;
- mortality definition;
- outcome-generation logic; or
- dataset postprocessing code.

For example:

```bash
rm "Torch Datasets/CAPAI/train.pt"
rm "Torch Datasets/CAPAI/val.pt"
rm "Torch Datasets/CAPAI/test.pt"
```

The next relevant training or evaluation run will recreate the missing files.

## Loading a dataset manually

A dataset file can be inspected with PyTorch:

```python
import torch

path = "Torch Datasets/CAPAI/train.pt"
data = torch.load(path, map_location="cpu")

print(type(data))

if isinstance(data, dict):
    print(data.keys())
```

Only load `.pt` files created by a trusted source. PyTorch serialisation can execute arbitrary code during deserialisation when unsafe pickle-based content is loaded.

## Compatibility requirements

Before using a `.pt` dataset with a trained model, confirm that:

1. the requested task label is present;
2. required static and dynamic features are available;
3. feature ordering matches the stored metadata;
4. categorical encodings are compatible;
5. continuous variables use the training-derived transformations;
6. the temporal sampling interval matches training;
7. the mortality definition matches the checkpoint; and
8. subject and episode identifiers remain aligned with their samples.

The Slaider evaluation workflow checks several of these conditions automatically, but preserving the correct dataset-model pairing remains essential.

## Reproducibility

For each generated dataset, record:

- source clinical dataset and release;
- Slaider Preprocessor commit;
- model-pipeline commit;
- preprocessing configuration;
- patient-level partition files;
- mortality definition;
- selected features;
- temporal sampling interval;
- generation date; and
- Python, PyTorch, NumPy, and pandas versions.

Where storage allows, retain checksums for the generated files. For example:

```bash
sha256sum "Torch Datasets/CAPAI/"*.pt
sha256sum "Torch Datasets/MIMIC4/"*.pt
```

## Storage and version control

PyTorch datasets can be large and contain derived clinical information and linkable dataset identifiers. They should not be committed to public source control.

Recommended `.gitignore` rules are:

```gitignore
# Generated PyTorch datasets
Torch Datasets/CAPAI/*
Torch Datasets/MIMIC4/*

# Retain directory documentation
!Torch Datasets/README.md
```

If this README and `.gitignore` are already located inside `Torch Datasets/`, equivalent local rules are:

```gitignore
CAPAI/*
MIMIC4/*
!README.md
```

For collaborative experiments, generated datasets should be stored in an approved research-data location rather than Git. Ensure that access controls match those required for the source CAP-AI and MIMIC-IV data.

## Data governance

Although these files do not contain the original raw tables, they remain derived clinical-data artifacts. Users must:

- store them only in approved locations;
- restrict access to authorised researchers;
- avoid public redistribution;
- follow the source datasets' data-use agreements;
- protect patient, admission, and episode identifiers; and
- securely delete obsolete copies according to institutional policy.

This directory contains no clinical datasets by default and does not grant access to CAP-AI or MIMIC-IV.

## Troubleshooting

### The dataset is not generated

Confirm that the corresponding source directory exists under:

```text
Slaider Preprocessor/Task Datasets/<DATASET>/
```

and contains the required list files and episode time series.

### A required feature is missing

Regenerate the task dataset using the expected preprocessing configuration, then delete the old `.pt` file and rerun conversion.

### Dataset and checkpoint mortality settings disagree

Regenerate the `.pt` files using the same post-discharge mortality option used during model training.

### The sampling interval is incompatible

Reprocess the source time series using the interval recorded in the training dataset or retrain the model using the new interval.

### `torch.load` fails

Check that the file is complete, was generated using a compatible PyTorch/Python environment, and has not been corrupted during transfer. If needed, regenerate it from the task CSV files rather than attempting to repair the serialised file.

## Project

**Slaider**  
School of Computing and Mathematical Sciences  
University of Leicester

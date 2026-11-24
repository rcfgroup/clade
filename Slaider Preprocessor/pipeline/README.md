# Clinical Data Preprocessing Pipeline

Utilities for preparing patient-level clinical data for machine-learning experiments in the **Slaider** project. The code supports ingestion and harmonisation of MIMIC-IV-style and CAPAI-style data, subject-level dataset construction, clinical time-series cleaning, discretisation, feature preparation, and patient-level train/validation/test splitting.

This directory is adapted from the [MedFuse](https://github.com/nyuad-cai/MedFuse) preprocessing workflow and has been updated for Python 3 and extended for the datasets and processing requirements used in this project.

## Directory contents

| File | Purpose |
|---|---|
| `csvParse.py` | Reads raw clinical CSV tables, validates and harmonises fields, filters cohorts, derives mortality labels, processes diagnoses/events, and partitions data into subject-level files. |
| `preprocessing.py` | Preprocesses static and time-varying features, including demographic encoding, item-ID mapping, clinical range filtering, unit conversion, outlier handling, and event cleaning. |
| `subject.py` | Provides subject-level readers and transformations for stays, diagnoses, and events, including stay-specific event extraction and conversion of long-format events into time-series data. |
| `util.py` | General utilities, including CSV loading, temporal dataset splitting, MEWS-related calculations, NEWS2-derived consciousness estimation, and clinical time-series discretisation/imputation. |
| `split_train_and_test.py` | Creates patient-level training and test partitions using predefined split files. |
| `split_train_val.py` | Further divides the training cohort into training and validation sets using predefined patient-level validation splits. |

## Pipeline overview

A typical workflow is:

```text
Raw clinical tables
        |
        v
   csvParse.py
  - read/validate tables
  - harmonise schemas
  - filter cohort
  - derive outcomes
  - create subject folders
        |
        v
    subject.py
  - read subject records
  - select stay events
  - construct time series
        |
        v
 preprocessing.py
  - encode demographics
  - map clinical variables
  - clean units/values
  - remove/cap outliers
        |
        v
      util.py
  - discretise time series
  - impute missing values
  - derive auxiliary scores
        |
        v
 train / validation / test datasets
```

Patient-level splitting is used so that records belonging to the same patient are not distributed across different dataset partitions.

## Main functionality

### Raw data parsing and cohort construction

`csvParse.py` contains utilities to:

- read patient, admission, ICU-stay, diagnosis, and large event tables;
- standardise identifiers and timestamps across supported datasets;
- merge tables at subject or admission level;
- filter patients by age, admission duration, ICU-stay count, transfers, and respiratory/pneumonia diagnoses;
- generate in-hospital and in-unit mortality labels;
- process large event tables row-by-row to reduce memory requirements; and
- organise stays, diagnoses, and events into patient-specific directories.

### Feature and time-series preprocessing

`preprocessing.py` provides transformations for both episodic and longitudinal data, including:

- gender, ethnicity, insurance, language, and marital-status encoding;
- construction of episodic feature tables;
- mapping dataset-specific item IDs to standard clinical variables;
- clinical range checking and outlier handling;
- cleaning of blood pressure, capillary refill, FiO2, oxygen saturation, laboratory values, temperature, weight, and height; and
- unit harmonisation for common clinical measurements.

### Subject-level processing

`subject.py` works with the patient folders generated during parsing. It supports:

- reading `stays.csv`, `diagnoses.csv`, and `events.csv`;
- extracting events belonging to a specific hospital/ICU stay and time window;
- expressing event times as hours from a reference time;
- pivoting long-format clinical events into multivariable time series; and
- extracting the first valid measurement of a variable.

### Dataset utilities

`util.py` contains reusable utilities for:

- patient-level temporal train/validation/test splitting;
- Modified Early Warning Score (MEWS) calculations;
- inference of consciousness state from NEWS2 components where appropriate; and
- regularising irregular clinical time series using configurable time bins and missing-data imputation.

The `ClinicalDataStandardizer` supports the following imputation strategies:

- `previous` - forward fill, with backward-fill fallback;
- `next` - backward fill, with forward-fill fallback;
- `normal_value` - use configured clinical normal values; and
- `zero` - replace missing values with zero.

## Expected subject structure

Several utilities assume data have been reorganised into patient-specific directories, for example:

```text
subjects/
├── 100001/
│   ├── stays.csv
│   ├── diagnoses.csv
│   └── events.csv
├── 100002/
│   ├── stays.csv
│   ├── diagnoses.csv
│   └── events.csv
└── ...
```

After train/test partitioning, the patient directories are moved under partition-specific folders:

```text
subjects/
├── train/
│   └── <patient_id>/
└── test/
    └── <patient_id>/
```

The training list can subsequently be divided into training and validation list files using `split_train_val.py`.

## Requirements

The modules directly use the following Python packages:

- Python 3
- `numpy`
- `pandas`
- `tqdm`

The code also uses standard-library modules including `argparse`, `csv`, `json`, `os`, `pickle`, `platform`, `re`, and `shutil`.

Install the core external dependencies with:

```bash
pip install numpy pandas tqdm
```

## Usage examples

### Split subject directories into train and test sets

```bash
python split_train_and_test.py /path/to/subjects
```

The script selects a predefined split file from `resources/` according to whether the supplied path identifies the CAPAI or MIMIC-IV dataset.

### Create train and validation list files

```bash
python split_train_val.py /path/to/dataset
```

This reads `train/listfile.csv`, applies the predefined patient-level validation split, and writes:

```text
train_listfile.csv
val_listfile.csv
test_listfile.csv
```

### Read one patient's data

```python
from pipeline.subject import read_stays, read_events

subject_path = "/path/to/subjects/100001"

stays = read_stays(subject_path)
events = read_events(subject_path)
```

### Discretise a clinical time series

```python
from pipeline.util import ClinicalDataStandardizer

standardizer = ClinicalDataStandardizer(
    config_path="resources/discretizer_config.json",
    timestep=1.0,
    impute_strategy="previous",
    start_time="zero",
)

regular_series = standardizer.discretize(timeseries)
```

The first column supplied to `discretize()` must be `Hours`; remaining columns must correspond to channels defined in the configuration file.

## Resources and dataset assumptions

The split scripts expect predefined patient allocation files under a local `resources/` directory. Dataset-specific branches currently recognise path names containing `mimic4`/`mimic` or `capai`, so directory naming is part of the current configuration.

Raw clinical datasets are **not included** in this directory. Users are responsible for obtaining the relevant data and complying with their access, governance, and data-use requirements.

## Provenance

The preprocessing code was originally sourced from the NYUAD CAI **MedFuse** repository and subsequently reviewed, adapted from Python 2 to Python 3, and extended for the Slaider project.

- Original project: [nyuad-cai/MedFuse](https://github.com/nyuad-cai/MedFuse)
- Project: Slaider
- Affiliation: School of Computing and Mathematical Sciences, University of Leicester

## Notes

This directory is research code. Before using it to reproduce experiments on a new dataset, check dataset-specific column names, item-ID mappings, clinical ranges, split resources, and preprocessing configuration files. In particular, several functions select behaviour from the dataset name embedded in the supplied path.

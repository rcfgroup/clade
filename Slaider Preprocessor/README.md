# Slaider Preprocessor

**Slaider Preprocessor** is the data-preparation pipeline used to transform raw **CAP-AI** and **MIMIC-IV** clinical data into harmonised, model-ready longitudinal datasets for the Slaider project.

The repository provides dataset-specific extraction workflows together with shared preprocessing utilities for cohort construction, clinical-event cleaning, episode generation, time-series discretisation, patient-level data splitting, and creation of prediction-task datasets.

> **Important:** Raw clinical datasets are **not distributed with this repository**. Users must obtain authorised access independently and place the required files under `Raw Datasets/` using the names and directory structures expected by the preprocessing code.

## Overview

The preprocessing workflow is designed to produce a consistent representation of clinical episodes across CAP-AI and MIMIC-IV despite differences in their original schemas.

At a high level:

```text
Raw clinical data
        |
        v
Cohort / subject extraction
        |
        v
Clinical-event cleaning and harmonisation
        |
        v
Admission / ICU episode extraction
        |
        v
Time-series discretisation and imputation
        |
        v
Patient-level train / validation / test splitting
        |
        v
Dynamic prediction-task construction
        |
        v
Model-ready datasets
```

The resulting task datasets support longitudinal prediction using repeated clinical measurements, including outcomes for **in-hospital mortality**, **post-discharge mortality**, and **remaining hospital length of stay**.

## Repository structure

```text
Slaider Preprocessor/
├── pipeline/
│   ├── capai_scripts/
│   │   ├── extract_subjects.py
│   │   ├── extract_episodes_from_subjects.py
│   │   └── create_task_dataset.py
│   │
│   ├── mimic4scripts/
│   │   ├── extract_subjects_iv.py
│   │   ├── validate_events.py
│   │   ├── extract_episodes_from_subjects.py
│   │   └── create_task_datasets.py
│   │
│   ├── resources/
│   │   └── ...
│   │
│   ├── csvParse.py
│   ├── preprocessing.py
│   ├── subject.py
│   ├── util.py
│   ├── split_train_and_test.py
│   └── split_train_val.py
│
├── Raw Datasets/
│   ├── capai/
│   └── MIMIC4/
│
├── Preprocessed Datasets/
│   ├── CAPAI/
│   └── MIMIC4/
│
├── Task Datasets/
│   ├── CAPAI/
│   └── MIMIC4/
│
├── shell_scripts/
│   ├── capai_preprocess.sh
│   └── mimic4_preprocess.sh
│
└── README.md
```

Individual directories contain additional README files describing their scripts and assumptions in greater detail.

## Supported datasets

### CAP-AI

The CAP-AI workflow expects the following raw source files:

```text
Raw Datasets/capai/
├── 20220221_admissions.csv
├── 20220221_eobs.csv
└── 20220221_oxygen.csv
```

These files are used to construct the target admission cohort, harmonise clinical observations, generate longitudinal episodes, and derive outcome labels.

### MIMIC-IV

MIMIC-IV should retain its standard hospital and ICU directory layout. The preprocessing workflow uses, at minimum:

```text
Raw Datasets/MIMIC4/
├── hosp/
│   ├── patients.csv
│   ├── admissions.csv
│   ├── diagnoses_icd.csv
│   └── d_icd_diagnoses.csv
└── icu/
    ├── icustays.csv
    └── chartevents.csv
```

The MIMIC-IV workflow additionally validates the relationship between clinical events, hospital admissions, and ICU stays before constructing episodes.

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd "Slaider Preprocessor"
```

### 2. Create a Python environment

Using `venv`:

```bash
python -m venv .venv
source .venv/bin/activate
```

or create an equivalent Conda environment.

### 3. Install dependencies

The preprocessing modules require Python 3 and use packages including:

```text
numpy
pandas
tqdm
```

Install the core dependencies with:

```bash
pip install numpy pandas tqdm
```

If the repository provides an environment or requirements file, prefer installing from that file to reproduce the original software environment.

## Raw data setup

Raw datasets must be downloaded separately from their authorised providers. They are intentionally excluded from version control.

Once access has been obtained, place the datasets under `Raw Datasets/` using the expected names described above.

Do **not** rename raw files or flatten the MIMIC-IV `hosp/` and `icu/` directories unless the corresponding preprocessing code is also updated.

## Running the preprocessing pipeline

The easiest way to run a complete preprocessing workflow is through the shell scripts provided with the repository.

Commands should be run from the **repository root** because module imports and several input/output paths are relative to this location.

### CAP-AI

```bash
bash shell_scripts/capai_preprocess.sh
```

The CAP-AI pipeline performs:

```text
Raw CAP-AI data
      |
      v
extract_subjects
      |
      v
extract_episodes_from_subjects
      |
      v
split_train_and_test
      |
      v
create_task_dataset
      |
      v
split_train_val
```

The demographic mapping used by the supplied workflow is:

```text
UK>Global_numeric
```

### MIMIC-IV

```bash
bash shell_scripts/mimic4_preprocess.sh
```

The MIMIC-IV pipeline performs:

```text
Raw MIMIC-IV
      |
      v
extract_subjects_iv
      |
      v
validate_events
      |
      v
extract_episodes_from_subjects
      |
      v
split_train_and_test
      |
      v
create_task_datasets
      |
      v
split_train_val
```

The demographic mapping used by the supplied workflow is:

```text
US>Global_numeric
```

### MIMIC-IV input path

The supplied MIMIC-IV shell script contains an environment-specific raw-data path. Before running it on another machine, update the first argument supplied to `extract_subjects_iv` to point to your authorised MIMIC-IV installation, for example:

```bash
"./Raw Datasets/MIMIC4"
```

## Shared preprocessing modules

The `pipeline/` directory contains functionality shared between the two datasets.

| Module | Role |
|---|---|
| `csvParse.py` | Raw table parsing, cohort filtering, outcome generation, diagnoses/events processing, and subject-level data organisation. |
| `preprocessing.py` | Demographic encoding, clinical-variable mapping, unit harmonisation, validity checking, and outlier handling. |
| `subject.py` | Reading subject-level records, extracting stay-specific events, and converting event tables to clinical time series. |
| `util.py` | Time-series discretisation, missing-value imputation, temporal splitting, and auxiliary clinical-score utilities. |
| `split_train_and_test.py` | Applies predefined patient-level test allocations and creates train/test subject partitions. |
| `split_train_val.py` | Applies predefined validation assignments to construct final train/validation/test list files. |

## Dataset-specific workflows

### CAP-AI workflow

CAP-AI preprocessing includes:

- admission and observation parsing;
- cohort filtering;
- clinical-variable harmonisation;
- mortality-label generation;
- temporal patient splitting;
- admission-level episode generation;
- clinical time-series discretisation and imputation; and
- dynamic prediction-task construction.

### MIMIC-IV workflow

MIMIC-IV preprocessing includes:

- patient, admission, ICD diagnosis, and ICU-stay integration;
- respiratory/pneumonia cohort construction;
- selected ITEMID extraction;
- event-to-admission and event-to-ICU validation;
- ITEMID-to-variable harmonisation;
- clinical plausibility filtering;
- ICU episode generation;
- required vital-sign coverage checks;
- time-series discretisation; and
- dynamic prediction-task construction.

## Generated data

### Preprocessed datasets

Intermediate patient- and episode-level data are written under:

```text
Preprocessed Datasets/
├── CAPAI/
└── MIMIC4/
```

Depending on the processing stage, these directories may contain:

```text
<subject_id>/
├── stays.csv
├── events.csv
├── episode1.csv
├── episode1_timeseries.csv
├── episode2.csv
├── episode2_timeseries.csv
└── ...
```

The train/test splitting stage subsequently organises patient directories into dataset partitions.

### Task datasets

Model-ready data are written under:

```text
Task Datasets/
├── CAPAI/
└── MIMIC4/
```

Each partition contains episode time-series files together with list files describing the available prediction points and their targets.

A task row represents a prediction time within an episode rather than simply one patient or one admission. For remaining length of stay, the target is calculated as:

```text
remaining LOS = total hospital LOS - prediction time
```

## Train, validation, and test splitting

Splitting is performed at the **patient level** using predefined dataset-specific allocation files. This is important because a single patient can contribute multiple observations or episodes; splitting individual rows instead would introduce patient overlap between model development and evaluation data.

The workflow first separates train and test patients and subsequently applies the predefined validation allocation to the training data.

## Configuration and resources

The preprocessing workflows use resource files for operations such as:

- clinical-channel definitions;
- clinical normal values;
- missing-data imputation;
- ITEMID-to-variable mappings;
- physiologically valid and outlier ranges; and
- predefined validation/test patient allocations.

These resources are maintained with the preprocessing code. Review them before applying the pipeline to a different dataset version or cohort.

## Reproducibility

For reproducible preprocessing:

1. use the same raw dataset release;
2. use a fixed repository commit;
3. use the same Python environment and package versions;
4. preserve the resource/configuration files used for the experiment;
5. preserve the predefined patient split files; and
6. record any changes to cohort definitions, variable mappings, clinical ranges, or imputation rules.

Training-task rows use a fixed shuffle seed where implemented, while evaluation data use deterministic ordering.

## Data availability and governance

Clinical datasets are **not included in this repository**.

Users are responsible for obtaining the necessary permissions and complying with the conditions imposed by each dataset provider and their own institution. In particular:

- do not commit raw clinical data to Git;
- do not redistribute restricted datasets;
- store datasets only in approved locations;
- treat generated subject, episode, and task files as potentially sensitive data; and
- comply with all applicable data-use agreements and institutional information-governance requirements.

A repository `.gitignore` should exclude at least:

```gitignore
Raw Datasets/*
Preprocessed Datasets/*
Task Datasets/*
```

README files or empty-directory placeholders can be explicitly re-included if required.

## Research-code considerations

This repository contains research preprocessing code rather than a general-purpose clinical data package. Several assumptions are project-specific, including:

- respiratory/pneumonia cohort definitions;
- admission-duration criteria;
- demographic coding systems;
- required clinical-variable coverage;
- MIMIC-IV ITEMID mappings;
- physiologic validity ranges;
- time-series discretisation and imputation settings;
- predefined patient splits; and
- outcome definitions.

Review these assumptions carefully before using the pipeline for a new dataset, prediction task, or external validation study.

## Provenance

Parts of the preprocessing workflow were adapted from the **MedFuse** project and migrated or extended for Python 3 and the requirements of Slaider.

Original MedFuse repository:

https://github.com/nyuad-cai/MedFuse

The Slaider-specific pipeline extends this workflow to support CAP-AI and MIMIC-IV preprocessing within a common longitudinal modelling framework.

## Project

**Slaider**  
School of Computing and Mathematical Sciences  
University of Leicester

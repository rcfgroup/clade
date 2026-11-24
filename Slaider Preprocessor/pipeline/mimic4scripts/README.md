# MIMIC-IV Dataset Construction

Scripts for converting raw MIMIC-IV clinical data into validated patient-level records, ICU episodes, and model-ready datasets for the **Slaider** project.

This directory implements the MIMIC-IV-specific dataset construction workflow. It extracts respiratory/pneumonia admissions, validates event-to-stay relationships, converts raw ITEMID-based observations into harmonised clinical time series, and generates dynamic prediction samples for mortality and remaining hospital length of stay.

## Directory contents

| File | Purpose |
|---|---|
| `extract_subjects_iv.py` | Extracts the target MIMIC-IV cohort, generates temporal train/validation/test assignments, and writes patient-level stays and clinical events. |
| `validate_events.py` | Validates extracted events against hospital and ICU stay identifiers, recovers missing ICU stay IDs when possible, removes inconsistent events, and rewrites cleaned event files. |
| `extract_episodes_from_subjects.py` | Maps ITEMIDs to clinical variables, cleans observations, extracts ICU episodes, discretises time series, applies inclusion requirements, and generates cohort/channel statistics. |
| `create_task_datasets.py` | Converts processed ICU episodes into train/test model datasets with repeated prediction points and mortality/remaining-LOS targets. |

## Pipeline overview

The intended processing order is:

```text
Raw MIMIC-IV
     |
     v
extract_subjects_iv.py
  - merge patients, admissions and ICU stays
  - apply cohort criteria
  - identify respiratory/pneumonia admissions
  - derive mortality labels
  - create temporal dataset splits
  - extract selected clinical events
     |
     v
validate_events.py
  - validate hadm_id / stay_id relationships
  - recover missing ICU stay IDs
  - remove unrecoverable or inconsistent events
     |
     v
extract_episodes_from_subjects.py
  - map MIMIC ITEMIDs to clinical variables
  - clean values and remove outliers
  - require core vital-sign coverage
  - extract individual ICU episodes
  - discretise irregular time series
  - generate dataset statistics
     |
     v
patient-level train/test partitioning
     |
     v
create_task_datasets.py
  - generate dynamic prediction points
  - attach mortality outcomes
  - derive remaining hospital LOS
  - create model list files
     |
     v
Model-ready MIMIC-IV datasets
```

The scripts use the repository's shared `pipeline` package for parsing, preprocessing, subject-level operations, discretisation, and temporal dataset splitting.

## 1. Subject extraction

`extract_subjects_iv.py` constructs the initial study cohort from the standard MIMIC-IV directory layout.

Expected inputs include:

```text
<mimic4_root>/
├── hosp/
│   ├── patients.csv
│   ├── admissions.csv
│   ├── diagnoses_icd.csv
│   └── d_icd_diagnoses.csv
└── icu/
    ├── icustays.csv
    └── chartevents.csv
```

By default, `icu/chartevents.csv` is processed as the event source. Other event tables can be supplied using `--event_tables`.

The script:

- combines patient, hospital-admission, and ICU-stay information;
- retains hospital stays of at least 4 hours and no more than 10 days;
- applies the project age criteria;
- derives in-hospital and 30-day post-discharge mortality labels;
- uses ICD diagnoses to select respiratory/pneumonia-related admissions;
- creates patient-level temporal train, validation, and test assignments;
- selects a predefined set of respiratory-relevant MIMIC ITEMIDs; and
- writes stays and events into patient-specific directories.

Typical output:

```text
<subjects_output>/
├── all_stays.csv
├── <subject_id>/
│   ├── stays.csv
│   └── events.csv
└── ...
```

The temporal split definitions are written to:

```text
resources/valset_iv_mimic4.csv
resources/testset_iv_mimic4.csv
```

## 2. Event validation

`validate_events.py` is intended to run after subject extraction and before episode generation. It checks whether every retained clinical event can be consistently associated with the extracted hospital and ICU stays.

For each patient it:

1. verifies that `stays.csv` contains valid and unique `stay_id` values;
2. removes events without a hospital-admission identifier (`hadm_id`);
3. removes events whose `hadm_id` is absent from the patient's retained stays;
4. resolves duplicates introduced when an admission contains multiple ICU stays;
5. removes event records containing ICU stay IDs that are inconsistent with `stays.csv`;
6. attempts to recover missing `stay_id` values by checking whether the event timestamp lies inside an ICU admission interval; and
7. rewrites `events.csv` using the validated records.

A validation summary reports total events, exclusions, recovered ICU stay IDs, unrecoverable IDs, and the final retained-event percentage.

> **Important:** this script modifies each patient's `events.csv` in place. Keep the original extracted data or regenerate it with `extract_subjects_iv.py` if an unmodified copy is required.

## 3. ICU episode extraction

`extract_episodes_from_subjects.py` transforms validated patient records into modelling episodes corresponding to individual ICU stays.

### Clinical variable mapping

Raw MIMIC ITEMIDs are translated into harmonised clinical variables using:

```text
resources/itemid_to_variable_map.csv
```

The mapped events are cleaned and checked against the clinical limits in:

```text
resources/variable_ranges.csv
```

Pulse pressure is additionally calculated when both systolic and diastolic blood pressure are available.

### Episode inclusion

An ICU stay is retained only if it contains at least one valid observation of every required core vital sign:

- Heart Rate
- Temperature
- Systolic blood pressure
- Diastolic blood pressure
- Respiratory rate
- Oxygen saturation

This creates a common minimum feature set before the episode enters downstream modelling.

### Time-series construction

For each retained ICU stay, the script:

- selects events within the ICU interval;
- expresses measurement times relative to hospital admission;
- converts long-format measurements into multivariable time series;
- sanitises implausible clinical values;
- discretises irregular measurements with `ClinicalDataStandardizer`;
- removes height and weight from the dynamic episode representation; and
- writes episode-level static and longitudinal files.

Patient directories therefore gain files such as:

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

The episode metadata contains patient/stay characteristics and outcome information, while `episodeN_timeseries.csv` contains the corresponding discretised longitudinal observations.

### Dataset metadata

The script writes two metadata files under the MIMIC-IV task-dataset directory:

```text
Task Datasets/MIMIC4/
├── channel_info.json
└── stats.json
```

`channel_info.json` records whether retained time-series variables are categorical or continuous. Continuous channels include placeholders for training-set mean and standard deviation, while categorical channels store their supported numeric range.

`stats.json` records train/test cohort summaries including:

- number of retained subjects;
- gender distribution;
- race distribution;
- age groups, mean, and standard deviation;
- previous-admission counts;
- time-to-first-retained-measurement statistics;
- mortality counts;
- post-discharge mortality counts; and
- hospital length-of-stay distributions.

## 4. Prediction-task construction

`create_task_datasets.py` converts partitioned episode files into model-ready train and test datasets.

It requires an input structure resembling:

```text
<partitioned_subjects>/
├── train/
│   └── <subject_id>/
│       ├── episode1.csv
│       └── episode1_timeseries.csv
└── test/
    └── <subject_id>/
        ├── episode1.csv
        └── episode1_timeseries.csv
```

For each episode, the script:

- excludes ICU stays shorter than 4 hours by default;
- restricts observations to the corresponding hospital stay;
- uses retained event times as dynamic prediction points;
- associates each prediction point with static patient/stay information;
- attaches in-hospital and post-discharge mortality labels; and
- calculates remaining hospital length of stay.

For hospital length of stay `LOS` and prediction time `t`:

```text
y_los = LOS - t
```

Training samples are shuffled using the fixed seed `49297`; test samples are sorted to preserve deterministic evaluation order.

The output is:

```text
<task_dataset>/
├── train/
│   ├── <subject_id>_episodeN_timeseries.csv
│   └── listfile.csv
└── test/
    ├── <subject_id>_episodeN_timeseries.csv
    └── listfile.csv
```

## Task list-file schema

Each row of `listfile.csv` represents one prediction point.

| Column | Description |
|---|---|
| `episode_file` | Episode time-series file. |
| `timer` | Prediction time in hours. |
| `sub_id` | MIMIC-IV subject identifier. |
| `stay_id` | ICU stay identifier. |
| `hadm_id` | Hospital-admission identifier. |
| `prev_admit` | Previous-admission feature. |
| `race` | Encoded race/ethnicity. |
| `gender` | Encoded gender. |
| `age` | Patient age. |
| `insurance` | Encoded insurance information. |
| `language` | Encoded language information. |
| `status` | Encoded status/marital-status information. |
| `y_m` | In-hospital mortality label. |
| `y_m_p` | Post-discharge mortality label. |
| `y_los` | Remaining hospital length of stay in hours. |

## Requirements

Python 3 is required along with:

```text
numpy
pandas
tqdm
```

Install the external dependencies with:

```bash
pip install numpy pandas tqdm
```

The repository root must also be importable so that the shared `pipeline` modules can be resolved.

## Configuration files

The episode-extraction stage expects:

```text
resources/
├── itemid_to_variable_map.csv
├── normalizer_config.json
├── variable_ranges.csv
├── testset_iv_mimic4.csv
└── valset_iv_mimic4.csv
```

### `itemid_to_variable_map.csv`

Maps MIMIC ITEMIDs to the harmonised clinical variables used by the modelling pipeline.

### `variable_ranges.csv`

Defines acceptable and outlier ranges used to identify or constrain implausible clinical measurements.

### `normalizer_config.json`

Defines channels and their properties for time-series discretisation and missing-value handling, including categorical-channel definitions and permissible values.

## Usage

Run the commands from an environment where the repository's `pipeline` package is importable.

### Step 1: Extract MIMIC-IV subjects

```bash
python extract_subjects_iv.py \
    /path/to/mimiciv \
    /path/to/subjects
```

To process alternative or additional event tables:

```bash
python extract_subjects_iv.py \
    /path/to/mimiciv \
    /path/to/subjects \
    --event_tables icu/chartevents.csv
```

### Step 2: Validate events

```bash
python validate_events.py /path/to/subjects
```

### Step 3: Extract ICU episodes

```bash
python extract_episodes_from_subjects.py /path/to/subjects
```

Optional configuration overrides include:

```bash
python extract_episodes_from_subjects.py /path/to/subjects \
    --variable_map_file /path/to/itemid_to_variable_map.csv \
    --reference_range_file /path/to/variable_ranges.csv \
    --normalizer_config_file /path/to/normalizer_config.json \
    --category_sys 'US>Global_numeric'
```

### Step 4: Partition patients

The output of episode extraction must be separated into patient-level `train/` and `test/` directories before task creation. Use the repository's patient-splitting utility with the generated `testset_iv_mimic4.csv` definition.

### Step 5: Create task datasets

```bash
python create_task_datasets.py \
    /path/to/partitioned_subjects \
    /path/to/task_dataset
```

## Reproducibility and leakage controls

The workflow includes several safeguards intended to keep model evaluation patient-independent and clinically consistent:

- temporal train/validation/test assignments are created at the patient level;
- episode events are associated with specific retained ICU stays;
- hospital and ICU identifiers are explicitly validated before episode construction;
- missing ICU identifiers are recovered only when event timestamps lie within the corresponding ICU interval;
- each modelled ICU episode must contain the same minimum set of core vital signs;
- training samples are shuffled with a fixed random seed; and
- test samples use deterministic ordering.

## MIMIC-IV data access

Raw MIMIC-IV data are not included in this repository. Users must obtain authorised access to MIMIC-IV separately and comply with its data-use requirements.

Do not commit extracted subject folders, clinical events, episode files, or task datasets to source control. These are generated clinical-data artifacts and may contain linkable dataset identifiers.

A project `.gitignore` can include, for example:

```gitignore
# Generated MIMIC-IV artifacts
subjects/
Task Datasets/MIMIC4/
all_stays.csv
channel_info.json
stats.json
```

## Provenance

The workflow is adapted from the NYUAD CAI **MedFuse** preprocessing code and has been reviewed and migrated from Python 2 to Python 3 for the Slaider project.

- Original project: https://github.com/nyuad-cai/MedFuse
- Project: Slaider
- Affiliation: School of Computing and Mathematical Sciences, University of Leicester

## Research-code notes

This pipeline contains project-specific assumptions, including the respiratory/pneumonia cohort definition, selected MIMIC ITEMIDs, 4-hour minimum and 10-day maximum hospital-stay criteria, required vital-sign coverage, relative resource paths, demographic categorisation, and metadata output locations. Review these assumptions before applying the workflow to a different MIMIC-IV release, cohort definition, or prediction task.

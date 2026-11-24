# CAP-AI Dataset Construction

Scripts for converting raw CAP-AI clinical records into patient-level files, admission-level episodes, and machine-learning datasets for dynamic outcome prediction in the **Slaider** project.

This directory implements the dataset-construction stages that sit above the shared `pipeline` utilities. It prepares respiratory admissions, cleans and regularises longitudinal observations, defines temporal patient splits, and generates samples for mortality and remaining length-of-stay modelling.

## Directory contents

| File | Purpose |
|---|---|
| `extract_subjects.py` | Reads and cleans raw CAP-AI admissions, observations, and oxygen records; filters the target cohort; derives outcomes and features; creates temporal split files; and writes patient-level `stays.csv` and `events.csv` files. |
| `extract_episodes_from_subjects.py` | Converts patient-level data into admission-level metadata and regularly sampled time-series files, adds derived features, and records cohort summary statistics. |
| `create_task_dataset.py` | Converts admission episodes into train/test task datasets by creating prediction samples at observed time points with mortality and remaining length-of-stay labels. |

## Workflow

Run the scripts in the following order:

```text
Raw CAP-AI CSV files
        |
        v
 extract_subjects.py
  - parse and harmonise sources
  - clean clinical measurements
  - filter the respiratory cohort
  - derive mortality outcomes
  - define temporal data splits
  - write patient-level files
        |
        v
 extract_episodes_from_subjects.py
  - separate hospital admissions
  - convert timestamps to elapsed hours
  - discretise and impute time series
  - create episode metadata
  - calculate dataset statistics
        |
        v
 patient-level train/test partitioning
        |
        v
 create_task_dataset.py
  - select valid episode measurements
  - generate dynamic prediction points
  - derive remaining LOS targets
  - write task list files
        |
        v
 Model-ready train and test datasets
```

The scripts depend on shared modules under the repository's `pipeline` package, particularly `csvParse`, `preprocessing`, `subject`, and `util`.

## Processing stages

### 1. Extract patient-level data

`extract_subjects.py` reads these raw CAP-AI files from the supplied data directory:

```text
20220221_admissions.csv
20220221_eobs.csv
20220221_oxygen.csv
```

Its main operations are:

- replacing administrative admission times with the first recorded observation time;
- combining admissions with arrival-to-first-measurement information;
- removing missing, duplicate, conflicting, or temporally invalid admissions;
- retaining admissions lasting more than 4 hours and no more than 10 days;
- applying the configured patient-age criteria;
- deriving in-hospital and 30-day post-discharge mortality labels;
- selecting respiratory/pneumonia admissions using configured ICD patterns;
- separating systolic and diastolic blood pressure;
- harmonising clinical variable names;
- applying clinical validity and outlier ranges;
- encoding supplemental oxygen as a binary feature;
- deriving pulse pressure;
- constructing temporal train, validation, and test assignments; and
- writing patient-specific stay and event files.

The generated patient structure is:

```text
<subjects_output>/
├── all_stays.csv
├── <subject_id>/
│   ├── stays.csv
│   └── events.csv
└── ...
```

The script also writes dataset resources used by later stages:

```text
resources/valset_iv_capai.csv
resources/testset_iv_capai.csv
Task Datasets/CAPAI/channel_info.json
```

### 2. Create admission episodes

`extract_episodes_from_subjects.py` processes each patient's hospital admissions independently. For every valid admission, it:

- selects events occurring between admission and discharge;
- expresses timestamps as elapsed hours from admission;
- orders the clinical channels consistently;
- discretises irregular measurements using `ClinicalDataStandardizer`;
- imputes missing observations according to the normaliser configuration;
- builds demographic and outcome metadata;
- calculates a consciousness feature from the available NEWS2 components; and
- writes one metadata file and one time-series file per episode.

The resulting files are stored inside each patient directory:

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

Episode metadata can include:

- patient and hospital-admission identifiers;
- previous-admission history;
- encoded ethnicity and gender;
- age;
- hospital length of stay;
- in-hospital mortality;
- post-discharge mortality; and
- time from hospital arrival to the first measurement.

The script additionally produces `Task Datasets/CAPAI/stats.json`, containing train/test summaries for demographics, previous admissions, age, waiting time, mortality, post-discharge mortality, and length-of-stay distributions.

### 3. Generate model-ready task data

`create_task_dataset.py` consumes episode files after patients have been divided into `train/` and `test/` directories. For each valid episode, it:

- retains events within the recorded hospital stay;
- excludes stays shorter than 4 hours by default;
- treats each retained measurement time as a prediction point;
- calculates remaining hospital length of stay at each prediction point;
- associates each sample with in-hospital and post-discharge mortality labels; and
- creates a partition-level `listfile.csv`.

Training samples are shuffled using a fixed random seed (`49297`), while test samples are sorted for reproducibility.

## Requirements

The scripts require Python 3 and the following external packages:

- `numpy`
- `pandas`
- `tqdm`

Install them with:

```bash
pip install numpy pandas tqdm
```

The repository must expose the shared processing package so imports such as the following resolve correctly:

```python
from pipeline.csvParse import *
from pipeline.preprocessing import assemble_episodic_data
from pipeline.subject import read_stays, read_events
from pipeline.util import ClinicalDataStandardizer
```

When running from the repository root, this will normally be handled by the project structure. Otherwise, add the repository root to `PYTHONPATH`.

## Configuration and resources

The scripts expect the following resources relative to their location:

```text
resources/
├── normalizer_config.json
├── variable_ranges.csv
├── testset_iv_capai.csv
└── valset_iv_capai.csv
```

### `normalizer_config.json`

Defines the clinical channels and their properties, including:

- whether each channel is categorical;
- allowed values for categorical channels;
- normal values used for imputation; and
- the mapping between channel identifiers and names.

### `variable_ranges.csv`

Defines four thresholds for each continuous clinical variable:

- `outlier_low`
- `valid_low`
- `valid_high`
- `outlier_high`

Values beyond the outlier limits are set to missing. Values outside the valid interval but within the outlier limits are capped at the nearest valid boundary.

## Usage

Run the following commands from an environment in which the repository's `pipeline` package is importable.

### Extract patient-level CAP-AI data

```bash
python extract_subjects.py \
    /path/to/raw/capai \
    /path/to/processed/subjects
```

Optional configuration overrides:

```bash
python extract_subjects.py \
    /path/to/raw/capai \
    /path/to/processed/subjects \
    --med_config_file /path/to/normalizer_config.json \
    --reference_range_file /path/to/variable_ranges.csv
```

### Extract admission-level episodes

```bash
python extract_episodes_from_subjects.py \
    /path/to/processed/subjects
```

Optional arguments:

```bash
python extract_episodes_from_subjects.py \
    /path/to/processed/subjects \
    --normalizer_config_file /path/to/normalizer_config.json \
    --category_sys 'UK>Global_numeric'
```

The demographic coding system defaults to `UK>Global_numeric`. The code also supports `UK>Local_numeric` when that mapping is available in the shared preprocessing module.

### Create prediction-task datasets

Before running this stage, arrange patient directories into train and test partitions:

```text
<partitioned_subjects>/
├── train/
│   └── <subject_id>/
└── test/
    └── <subject_id>/
```

Then run:

```bash
python create_task_dataset.py \
    /path/to/partitioned_subjects \
    /path/to/task_dataset
```

The output structure is:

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

Each row in the generated `listfile.csv` represents a prediction point rather than an entire admission.

| Column | Description |
|---|---|
| `episode_file` | Time-series file containing the episode measurements. |
| `timer` | Prediction time in hours from the episode reference time. |
| `hadm_id` | Hospital-admission identifier. |
| `sub_id` | Patient identifier. |
| `prev_admit` | Transformed count of recent previous admissions. |
| `race` | Encoded ethnicity/race category. |
| `gender` | Encoded gender category. |
| `age` | Age at admission. |
| `y_m` | In-hospital mortality label. |
| `y_m_p` | Post-discharge mortality label. |
| `y_los` | Remaining hospital length of stay in hours. |
| `time_since_arrival_in_hosp_mins` | Time from hospital arrival to the first recorded measurement. |

For an episode with total hospital length of stay `LOS` and a prediction time `t`, the remaining-length-of-stay target is:

```text
y_los = LOS - t
```

## Reproducibility and data leakage

- Dataset assignment is performed at the patient level.
- The initial train/validation/test assignment is temporal, based on each patient's latest admission date.
- Test-set ordering is deterministic.
- Training samples use a fixed shuffle seed.
- Episode events are constrained to their corresponding admission interval.

These controls reduce overlap between partitions and prevent events outside an admission from entering its episode.

## Data governance

Raw CAP-AI data are not included. Clinical records should be stored and processed only in approved environments and in accordance with the dataset's access agreement, institutional information-governance requirements, and applicable data-protection rules.

Generated patient directories, episode files, list files, and summary statistics may still contain sensitive or linkable identifiers. Do not commit generated clinical data to source control.

A suitable `.gitignore` entry is:

```gitignore
# Generated clinical datasets
subjects/
Task Datasets/
all_stays.csv
stats.json
channel_info.json
```

## Provenance

`create_task_dataset.py` was adapted from the NYUAD CAI [MedFuse](https://github.com/nyuad-cai/MedFuse) workflow and updated for Python 3. The CAP-AI subject and episode extraction scripts were developed for the Slaider project.

- Project: Slaider
- Affiliation: School of Computing and Mathematical Sciences, University of Leicester

## Research-code notes

This implementation contains project-specific assumptions, including fixed CAP-AI source file names, relative resource paths, respiratory ICD filters, default duration limits, and output locations for summary JSON files. Review these settings before applying the scripts to another dataset, directory layout, or prediction task.

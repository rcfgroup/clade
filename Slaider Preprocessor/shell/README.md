# Preprocessing Shell Scripts

This directory contains shell scripts that run the complete preprocessing pipelines for the **CAP-AI** and **MIMIC-IV** datasets.

Each script executes the relevant Python modules in the required order, from raw-data extraction through episode construction and patient-level dataset partitioning to the creation of model-ready train, validation, and test files.

## Directory contents

| Script | Purpose |
|---|---|
| `capai_preprocess.sh` | Runs the complete CAP-AI preprocessing pipeline. |
| `mimic4_preprocess.sh` | Runs the complete MIMIC-IV preprocessing pipeline, including event validation. |

## Requirements

Run the scripts from the **repository root**, because their input/output paths and Python module imports are relative to that location.

The following are required:

- Bash-compatible shell;
- Python 3;
- the repository's `pipeline` package;
- required Python dependencies, including `numpy`, `pandas`, and `tqdm`;
- preprocessing configuration files under the expected `resources/` locations; and
- authorised local copies of the corresponding raw datasets.

Install the main Python dependencies with:

```bash
pip install numpy pandas tqdm
```

The raw datasets are not included in this repository. See the README in `Raw Datasets/` for the expected source filenames and directory structures.

## Expected project structure

The scripts assume a repository layout similar to:

```text
repository-root/
├── pipeline/
│   ├── capai_scripts/
│   ├── mimic4scripts/
│   ├── split_train_and_test.py
│   └── split_train_val.py
├── Raw Datasets/
│   └── capai/
├── Preprocessed Datasets/
├── Task Datasets/
└── shell-scripts/
    ├── capai_preprocess.sh
    ├── mimic4_preprocess.sh
    └── README.md
```

Output directories are created or populated by the underlying Python modules.

## CAP-AI preprocessing

Run:

```bash
bash shell-scripts/capai_preprocess.sh
```

Alternatively, make the script executable:

```bash
chmod +x shell-scripts/capai_preprocess.sh
./shell-scripts/capai_preprocess.sh
```

The script runs the following stages:

1. **Subject extraction**

   ```bash
   python -m pipeline.capai_scripts.extract_subjects \
       "./Raw Datasets/capai" \
       "./Preprocessed Datasets/CAPAI"
   ```

   Reads the CAP-AI source tables, applies cohort and data-cleaning rules, and creates patient-level stay and event files.

2. **Episode extraction**

   ```bash
   python -m pipeline.capai_scripts.extract_episodes_from_subjects \
       "./Preprocessed Datasets/CAPAI" \
       --category_sys 'UK>Global_numeric'
   ```

   Converts patient records into admission-level metadata and regularly sampled clinical time series. Demographic categories use the UK-to-global numeric mapping.

3. **Train/test partitioning**

   ```bash
   python -m pipeline.split_train_and_test \
       "./Preprocessed Datasets/CAPAI"
   ```

   Moves patients into train and test partitions using the predefined CAP-AI patient split.

4. **Task-dataset construction**

   ```bash
   python -m pipeline.capai_scripts.create_task_dataset \
       "./Preprocessed Datasets/CAPAI" \
       "./Task Datasets/CAPAI/"
   ```

   Generates prediction samples and labels for mortality and remaining hospital length of stay.

5. **Train/validation partitioning**

   ```bash
   python -m pipeline.split_train_val \
       "./Task Datasets/CAPAI/"
   ```

   Creates the final training, validation, and test list files using the predefined validation cohort.

The script prints `CAP-AI preprocessing complete!` after all commands finish.

## MIMIC-IV preprocessing

Run:

```bash
bash shell-scripts/mimic4_preprocess.sh
```

Alternatively:

```bash
chmod +x shell-scripts/mimic4_preprocess.sh
./shell-scripts/mimic4_preprocess.sh
```

The script runs these stages:

1. **Subject extraction**

   ```bash
   python -m pipeline.mimic4scripts.extract_subjects_iv \
       <MIMIC_IV_ROOT> \
       "./Preprocessed Datasets/MIMIC4"
   ```

   Builds the MIMIC-IV respiratory cohort and writes patient-level stays and selected clinical events.

2. **Event validation**

   ```bash
   python -m pipeline.mimic4scripts.validate_events \
       "./Preprocessed Datasets/MIMIC4"
   ```

   Checks hospital- and ICU-stay identifiers, removes inconsistent events, and recovers missing ICU stay IDs where possible.

3. **Episode extraction**

   ```bash
   python -m pipeline.mimic4scripts.extract_episodes_from_subjects \
       "./Preprocessed Datasets/MIMIC4" \
       --category_sys 'US>Global_numeric'
   ```

   Maps MIMIC-IV ITEMIDs to harmonised variables, cleans measurements, and creates ICU episode time series using the US-to-global demographic coding scheme.

4. **Train/test partitioning**

   ```bash
   python -m pipeline.split_train_and_test \
       "./Preprocessed Datasets/MIMIC4"
   ```

   Applies the predefined patient-level MIMIC-IV train/test split.

5. **Task-dataset construction**

   ```bash
   python -m pipeline.mimic4scripts.create_task_datasets \
       "./Preprocessed Datasets/MIMIC4" \
       "./Task Datasets/MIMIC4/"
   ```

   Produces the model-ready MIMIC-IV task files and labels.

6. **Train/validation partitioning**

   ```bash
   python -m pipeline.split_train_val \
       "./Task Datasets/MIMIC4/"
   ```

   Generates the final training, validation, and test list files.

The script prints `MIMIC-IV preprocessing complete!` after all commands finish.

## Configure the MIMIC-IV input path

The supplied `mimic4_preprocess.sh` currently contains an environment-specific source path:

```bash
../../aa1515/t1_datasets/mimic-iv-3.1
```

Before running the script on another system, replace this path with the location of your authorised MIMIC-IV installation. For example:

```bash
"./Raw Datasets/MIMIC4"
```

The updated command would be:

```bash
python -m pipeline.mimic4scripts.extract_subjects_iv \
    "./Raw Datasets/MIMIC4" \
    "./Preprocessed Datasets/MIMIC4"
```

The MIMIC-IV root should preserve the expected `hosp/` and `icu/` subdirectories.

## Outputs

After successful execution, the scripts populate two main locations:

```text
Preprocessed Datasets/
├── CAPAI/
└── MIMIC4/
```

These directories contain patient-level stays and events, extracted episodes, time-series files, and train/test patient folders.

```text
Task Datasets/
├── CAPAI/
└── MIMIC4/
```

These directories contain copied episode time series and task list files for model training, validation, and testing.

## Failure handling

The current scripts execute their commands sequentially but do not explicitly stop when an intermediate command fails. For safer pipeline execution, add the following immediately after the shebang in each script:

```bash
set -euo pipefail
```

This prevents later stages from running with missing or incomplete outputs. A recommended header is:

```bash
#!/usr/bin/env bash
set -euo pipefail
```

Because some preprocessing stages move directories or overwrite cleaned event files, inspect error messages before rerunning a partially completed pipeline. When necessary, remove incomplete generated outputs and restart from a clean copy of the preprocessed data.

## Reproducibility and data governance

- Raw datasets must be downloaded separately and stored only in approved locations.
- Dataset splitting is performed at the patient level using predefined resource files.
- Generated clinical data should not be committed to source control.
- The scripts should be run using the same Python environment and configuration files across experiments.
- Record the MIMIC-IV release, input paths, code revision, and preprocessing configuration used for each experiment.

## Notes

The scripts automate the standard project workflow and assume that all expected source files, mappings, clinical ranges, normalisation settings, and split definitions are present. Review the dataset-specific README files for detailed descriptions of individual processing stages and their assumptions.

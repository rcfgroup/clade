# CLADE

**CLADE** is the software implementation accompanying the CLADE evaluation manuscript. It provides an end-to-end research workflow for preparing longitudinal clinical data, training prognostic models, and evaluating their behaviour beyond conventional aggregate performance metrics.

The repository combines two main components:

- **Slaider Preprocessor**, which transforms raw CAP-AI and MIMIC-IV data into harmonised longitudinal task datasets.
- **Slaider Trainer**, which converts those datasets to PyTorch format, trains the exemplar LSTM model, and performs the CLADE evaluation workflow.

CLADE is designed to evaluate not only whether a model performs well on average, but **how its predictive behaviour changes across time, clinical states, patient subgroups, and datasets**. The manuscript demonstrates this framework using pneumonia prognostic modelling, with mortality and remaining length of stay (LOS) as exemplar tasks.

> **Data availability:** Raw clinical datasets are not distributed with this repository. Users must obtain authorised access to the required datasets independently and place them in the locations and under the standard filenames expected by the preprocessing code.

## Repository overview

```text
Raw clinical datasets
        |
        v
+-------------------------+
|   Slaider Preprocessor  |
+-------------------------+
        |
        | cohort construction
        | clinical-data harmonisation
        | episode generation
        | temporal discretisation
        | patient-level splitting
        v
Model-ready task datasets
        |
        v
+-------------------------+
|     Slaider Trainer     |
+-------------------------+
        |
        | PyTorch conversion
        | LSTM training
        | checkpointing
        v
Trained prognostic model
        |
        v
+-------------------------+
|    CLADE Evaluation     |
+-------------------------+
        |
        | longitudinal discrimination
        | state-dependent calibration
        | clinically interpretable LOS error
        | internal/external comparison
        | subgroup analysis
        v
Evaluation results and plots
```

## Repository structure

```text
CLADE/
├── Slaider Preprocessor/
│   ├── pipeline/
│   │   ├── capai_scripts/
│   │   ├── mimic4scripts/
│   │   ├── resources/
│   │   ├── csvParse.py
│   │   ├── preprocessing.py
│   │   ├── subject.py
│   │   ├── util.py
│   │   ├── split_train_and_test.py
│   │   └── split_train_val.py
│   │
│   ├── Raw Datasets/
│   ├── Preprocessed Datasets/
│   ├── Task Datasets/
│   ├── shell_scripts/
│   └── README.md
│
├── Slaider Trainer/
│   ├── pipeline/
│   │   ├── LSTM_scripts/
│   │   │   ├── model.py
│   │   │   └── train_lstm.py
│   │   ├── evaluate_model.py
│   │   └── util.py
│   │
│   ├── Torch Datasets/
│   ├── Checkpoints/
│   ├── Results/
│   ├── shell_scripts/
│   └── README.md
│
└── README.md
```

Each major directory contains its own README with more detailed usage and implementation notes.

# CLADE evaluation framework

Conventional clinical-AI evaluation often summarises performance using aggregate metrics calculated over an entire cohort. Such summaries can conceal clinically important failure modes when performance varies over the course of an admission, between clinical states, across patient groups, or after transfer to a different healthcare setting.

CLADE extends this evaluation by examining model behaviour along several complementary dimensions.

## Longitudinal discrimination

For mortality prediction, CLADE evaluates the **trajectory of predictions across an admission**, rather than reducing the admission to a single prediction.

The implementation distinguishes clinically critical and non-critical periods and assesses whether the prediction trajectory behaves consistently with the observed outcome. It can additionally identify unstable or chaotic trajectories and report a rejection rate alongside sensitivity, specificity, and precision.

This makes it possible to distinguish a model that arrives at a correct aggregate prediction from one whose predictions are clinically inconsistent over time.

## State-dependent calibration

Calibration is evaluated both overall and according to clinical period.

This can reveal probability-reliability differences that are hidden by conventional aggregate calibration. The framework reports measures including:

- Brier score;
- expected calibration error (ECE);
- maximum calibration error (MCE);
- weighted calibration RMSE;
- calibration slope and intercept;
- Hosmer-Lemeshow statistics;
- Spiegelhalter statistics; and
- reliability curves with confidence intervals.

The manuscript exemplar showed that calibration behaviour can differ materially between critical and non-critical periods even when only one aggregate estimate would traditionally be reported.

## Clinically interpretable LOS evaluation

For remaining length of stay, CLADE extends conventional aggregate error metrics by considering **error direction, prediction timing, and clinical acceptability**.

Reported measures include:

- mean signed error;
- mean absolute error (MAE);
- root mean squared error (RMSE);
- mean absolute percentage error (MAPE);
- prediction within 24 hours;
- prediction at least 24 hours early; and
- prediction at least 24 hours late.

The framework can stratify performance by admission duration and prediction timing, allowing apparently similar absolute errors to be distinguished when their clinical implications differ.

## Internal and external generalisability

CLADE explicitly compares performance between cohorts rather than presenting independent cohort-specific estimates alone.

The implementation quantifies internal-to-external changes across discrimination, calibration, and regression metrics while propagating uncertainty in the estimates.

This is intended to expose multidimensional generalisability failures. For example, preservation of sensitivity following dataset transfer does not necessarily imply preservation of specificity, calibration, or LOS behaviour.

## Subgroup evaluation

External evaluation can additionally examine performance across:

- age groups;
- gender groups; and
- ethnicity/race groups.

Where appropriate, stabilised inverse-probability weighting is used to improve measured covariate balance before subgroup comparisons. Standardised mean differences are used to assess balance.

# Supported datasets

The exemplar implementation currently supports **CAP-AI** and **MIMIC-IV**.

## CAP-AI

CAP-AI is used as the principal model-development cohort in the supplied workflow.

The preprocessing code expects:

```text
Slaider Preprocessor/Raw Datasets/capai/
├── 20220221_admissions.csv
├── 20220221_eobs.csv
└── 20220221_oxygen.csv
```

These files are not included in the repository.

## MIMIC-IV

MIMIC-IV is supported as an external evaluation cohort. Preserve its standard directory layout, including:

```text
Slaider Preprocessor/Raw Datasets/MIMIC4/
├── hosp/
│   ├── patients.csv
│   ├── admissions.csv
│   ├── diagnoses_icd.csv
│   └── d_icd_diagnoses.csv
└── icu/
    ├── icustays.csv
    └── chartevents.csv
```

Users must obtain MIMIC-IV independently through its authorised distribution route and comply with its data-use requirements.

# Installation

## Clone the repository

```bash
git clone <repository-url>
cd CLADE
```

## Create a Python environment

For example:

```bash
python -m venv .venv
source .venv/bin/activate
```

## Install dependencies

The complete workflow uses packages including:

```text
numpy
pandas
tqdm
torch
scipy
scikit-learn
statsmodels
matplotlib
```

A minimal installation is:

```bash
pip install numpy pandas tqdm torch scipy scikit-learn statsmodels matplotlib
```

For GPU model training or inference, install the PyTorch build appropriate for the CUDA environment being used.

# Running the complete workflow

## 1. Obtain the clinical datasets

Download the datasets through their authorised providers and place them under:

```text
Slaider Preprocessor/Raw Datasets/
```

Follow the README in that directory for the required filenames and structure.

## 2. Preprocess CAP-AI

From the appropriate repository location, run:

```bash
bash "Slaider Preprocessor/shell_scripts/capai_preprocess.sh"
```

The CAP-AI workflow performs:

```text
subject extraction
      -> episode extraction
      -> patient-level train/test splitting
      -> task-dataset construction
      -> train/validation splitting
```

## 3. Preprocess MIMIC-IV

```bash
bash "Slaider Preprocessor/shell_scripts/mimic4_preprocess.sh"
```

The corresponding workflow performs:

```text
subject extraction
      -> event validation
      -> ICU episode extraction
      -> patient-level train/test splitting
      -> task-dataset construction
      -> train/validation splitting
```

Before execution, ensure that the MIMIC-IV source path in the shell script points to the authorised local installation.

## 4. Train the exemplar LSTM

For mortality prediction:

```bash
bash "Slaider Trainer/shell_scripts/train_lstm.sh" mortality y
```

For remaining LOS:

```bash
bash "Slaider Trainer/shell_scripts/train_lstm.sh" los n
```

The training workflow converts task CSVs to PyTorch datasets when necessary and stores the best model under:

```text
Slaider Trainer/Checkpoints/
```

## 5. Evaluate internally

For example:

```bash
bash "Slaider Trainer/shell_scripts/evaluate_lstm.sh" mortality CAPAI
```

The internal evaluation uses the held-out test cohort from the model-development dataset.

## 6. Evaluate externally

After internal evaluation:

```bash
bash "Slaider Trainer/shell_scripts/evaluate_lstm.sh" mortality MIMIC4
```

Running the internal evaluation first allows the external workflow to calculate direct internal-to-external performance differences using the stored internal results.

For LOS, the equivalent sequence is:

```bash
bash "Slaider Trainer/shell_scripts/evaluate_lstm.sh" los CAPAI
bash "Slaider Trainer/shell_scripts/evaluate_lstm.sh" los MIMIC4
```

# Generated artifacts

## Preprocessed clinical data

```text
Slaider Preprocessor/Preprocessed Datasets/
```

Contains subject-level records, episode metadata, and harmonised longitudinal time series.

## Task datasets

```text
Slaider Preprocessor/Task Datasets/
```

Contains model-ready episode files and train/validation/test list files.

## PyTorch datasets

```text
Slaider Trainer/Torch Datasets/
```

Contains serialised `train.pt`, `val.pt`, and `test.pt` representations used by the modelling pipeline.

## Model checkpoints

```text
Slaider Trainer/Checkpoints/
```

Contains trained model parameters and metadata.

## Evaluation results

```text
Slaider Trainer/Results/
├── CAPAI/
└── MIMIC4/
```

Results are generated separately for each evaluation dataset and may include JSON metric files and calibration plots.

# Reproducing the manuscript evaluation

A typical mortality reproduction sequence is:

```bash
# Preprocess datasets
bash "Slaider Preprocessor/shell_scripts/capai_preprocess.sh"
bash "Slaider Preprocessor/shell_scripts/mimic4_preprocess.sh"

# Train exemplar model
bash "Slaider Trainer/shell_scripts/train_lstm.sh" mortality y

# Internal CLADE evaluation
bash "Slaider Trainer/shell_scripts/evaluate_lstm.sh" mortality CAPAI

# External CLADE evaluation
bash "Slaider Trainer/shell_scripts/evaluate_lstm.sh" mortality MIMIC4
```

Repeat the training and evaluation sequence with `los` to reproduce the remaining-length-of-stay analyses.

Exact reproduction additionally depends on using the same dataset releases, cohort definitions, patient splits, preprocessing configuration, software versions, and randomisation settings as the manuscript experiments.

# Reproducibility

For each experiment, record at minimum:

- repository commit;
- CAP-AI/MIMIC-IV dataset version;
- patient-level split definitions;
- preprocessing configuration;
- outcome definition;
- selected static and dynamic features;
- temporal sampling interval;
- maximum sequence length;
- training hyperparameters;
- random seeds;
- checkpoint ID and checksum;
- evaluation configuration; and
- Python and package versions.

Generated `.pt` files are cached by the modelling workflow. Delete and regenerate them if preprocessing, feature definitions, outcome definitions, temporal resolution, or patient allocations change.

# Data availability and governance

**No raw clinical data are distributed with CLADE.**

Users are responsible for independently obtaining all required datasets and complying with their respective access conditions and institutional governance requirements.

In particular:

- do not commit raw clinical data to Git;
- do not redistribute restricted datasets;
- store raw and derived data only in approved locations;
- restrict access to authorised researchers;
- treat preprocessed datasets and PyTorch files as potentially sensitive derived clinical data;
- review applicable restrictions before sharing trained checkpoints; and
- remove identifiers from outputs intended for public dissemination.

A project-level `.gitignore` should exclude generated data and modelling artifacts as appropriate, for example:

```gitignore
# Clinical datasets
Slaider Preprocessor/Raw Datasets/*
Slaider Preprocessor/Preprocessed Datasets/*
Slaider Preprocessor/Task Datasets/*

# Model artifacts
Slaider Trainer/Torch Datasets/*
Slaider Trainer/Checkpoints/*.pth
Slaider Trainer/Results/*
```

README files can be explicitly re-included where required.

# Research software notice

CLADE is research software developed to accompany an evaluation methodology manuscript. The included pneumonia experiments provide an exemplar implementation of the framework and should not be interpreted as a validated clinical decision-support system.

The supplied cohort definitions, feature mappings, longitudinal criteria, clinical thresholds, statistical eligibility rules, subgroup definitions, and model architecture are research-specific. They should be reviewed and independently validated before CLADE is adapted to another prediction task, dataset, disease, or clinical environment.

# Provenance

Parts of the clinical preprocessing workflow were adapted from **MedFuse** and subsequently migrated or extended for the Slaider/CLADE implementation.

Original MedFuse repository:

https://github.com/nyuad-cai/MedFuse

# Citation

If you use CLADE in academic work, please cite the accompanying **CLADE evaluation manuscript**.

```bibtex
@article{clade,
  title   = {CLADE: [insert manuscript title]},
  author  = {[insert authors]},
  journal = {[insert journal or preprint server]},
  year    = {[insert year]},
  doi     = {[insert DOI when available]}
}
```

Replace the placeholder citation above with the final manuscript bibliographic information when available.

# Project

**CLADE**  
Software implementation of the CLADE clinical-AI evaluation framework  
School of Computing and Mathematical Sciences  
University of Leicester

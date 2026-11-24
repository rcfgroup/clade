# Raw Datasets

This directory is reserved for the raw clinical datasets used by the project.

## Data availability

The datasets are **not included in this repository** because they are subject to data-access, licensing, privacy, and information-governance restrictions. Users must obtain each dataset independently from its authorised provider and comply with the applicable data-use agreement.

After downloading the datasets, place the files in this directory using the standard directory and file names expected by the preprocessing code.

## Expected directory structure

```text
Raw Datasets/
├── CAPAI/
│   ├── 20220221_admissions.csv
│   ├── 20220221_eobs.csv
│   └── 20220221_oxygen.csv
└── MIMIC4/
    ├── hosp/
    │   ├── patients.csv
    │   ├── admissions.csv
    │   ├── diagnoses_icd.csv
    │   └── d_icd_diagnoses.csv
    └── icu/
        ├── icustays.csv
        └── chartevents.csv
```

Directory names may be adjusted when paths are supplied explicitly, but the file names and the internal MIMIC-IV `hosp/` and `icu/` layout should remain unchanged unless the corresponding preprocessing scripts are updated.

## CAP-AI

The CAP-AI preprocessing code expects the following files:

| File | Contents |
|---|---|
| `20220221_admissions.csv` | Hospital-admission and patient-level information. |
| `20220221_eobs.csv` | Electronic clinical observations and vital-sign measurements. |
| `20220221_oxygen.csv` | Supplemental-oxygen records. |

Place the files under:

```text
Raw Datasets/CAPAI/
```

The extraction script can then be called using this directory as its raw-data path, for example:

```bash
python extract_subjects.py \
    "Raw Datasets/CAPAI" \
    /path/to/processed/capai_subjects
```

## MIMIC-IV

Download MIMIC-IV through its authorised distribution route and preserve its standard folder layout. The current pipeline reads the following files:

| Relative path | Contents |
|---|---|
| `hosp/patients.csv` | Patient demographic and anchor information. |
| `hosp/admissions.csv` | Hospital-admission information. |
| `hosp/diagnoses_icd.csv` | Admission-level ICD diagnoses. |
| `hosp/d_icd_diagnoses.csv` | ICD diagnosis dictionary and descriptions. |
| `icu/icustays.csv` | ICU stay identifiers and admission/discharge times. |
| `icu/chartevents.csv` | ICU charted clinical measurements. |

Place the extracted dataset under:

```text
Raw Datasets/MIMIC4/
```

The subject-extraction stage can then be run with:

```bash
python extract_subjects_iv.py \
    "Raw Datasets/MIMIC4" \
    /path/to/processed/mimic4_subjects
```

By default, the MIMIC-IV extraction code processes `icu/chartevents.csv`. Additional supported event tables may be passed through the script's `--event_tables` argument when required.

## Important notes

- Do not rename the source CSV files unless you also update the paths used by the extraction scripts.
- Do not flatten the MIMIC-IV directory structure. The code expects the `hosp/` and `icu/` subdirectories.
- Compressed files must be extracted before use if the scripts are configured to read `.csv` files.
- Dataset versions may differ in schema. Confirm that required columns match those expected by the preprocessing code.
- Keep raw datasets read-only where possible. Processed subjects, episodes, partitions, and task datasets should be written to separate directories.
- Never commit raw or derived clinical data to Git.

## Suggested `.gitignore`

The repository should exclude all dataset contents while retaining this README:

```gitignore
# Raw clinical datasets
Raw Datasets/CAPAI/*
Raw Datasets/MIMIC4/*

# Keep directory documentation
!Raw Datasets/README.md
```

If the repository containing this file is already inside `Raw Datasets/`, the equivalent local rules are:

```gitignore
CAPAI/*
MIMIC4/*
!README.md
```

## Data governance

Users are responsible for:

- obtaining formal authorisation before accessing restricted datasets;
- completing any required training or credentialing;
- storing the data only in approved locations;
- preventing unauthorised sharing or redistribution;
- complying with the relevant data-use agreement and institutional policies; and
- ensuring that generated outputs are handled as potentially sensitive clinical data.

This repository provides preprocessing code only. It does not redistribute, provide access to, or grant permission to use CAP-AI or MIMIC-IV data.

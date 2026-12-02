# Leakage-Controlled EEG Microstate Classification

This repository contains the analysis code used to compare EEG microstate and conventional EEG features for binary classification of Alzheimer’s disease (AD), frontotemporal dementia (FTD), and healthy controls (HC) using the OpenNeuro `ds004504` dataset.

The analysis evaluates three pairwise tasks: AD vs HC, AD vs FTD, and HC vs FTD. It combines participant-level nested cross-validation with a separately held-out participant evaluation. Microstate templates are estimated from the training participants at each fitting stage. The code reports both epoch-level and participant-level metrics.

## Contents

- `leakfree_eeg.py` — analysis, validation, and report-generation script.
- This README — installation, input data layout, commands, and output descriptions.
- [`ANALYSIS_OVERVIEW.md`](ANALYSIS_OVERVIEW.md) — a concise explanation of the analysis stages and how the nested CV, fold-transfer, and held-out evaluation fit together.

The EEG data are not included in this repository. Obtain the dataset and its required preprocessed EEGLAB derivatives from OpenNeuro and follow the dataset’s access and citation requirements.

## Analysis workflow

The figure below summarizes the participant-level split, nested cross-validation, and held-out evaluation used in this project.

![Overview of the EEG classification workflow, including the participant-level split, nested cross-validation, feature sets, and held-out evaluation.](analysis_workflow.webp)

For a step-by-step explanation of the inner and outer folds, template estimation, source-fold transfer, and held-out evaluation, see the [Analysis Overview](ANALYSIS_OVERVIEW.md).

## Requirements

- Linux
- Python 3.14
- The pinned Python packages printed by the script
- Sufficient memory and disk space for EEG intermediates and analysis outputs
- Optional: a compatible NVIDIA GPU and CUDA 13 installation for the GPU backend

The CPU backend is the default. The GPU backend is optional and requires a compatible CuPy/CUDA setup.

## Installation

From the repository root, create a virtual environment and install the exact package versions listed by the script:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python leakfree_eeg.py --requirements | .venv/bin/python -m pip install -r /dev/stdin
```

If your system uses a different Python executable name, substitute it consistently in these commands. The source currently targets Python 3.14.

## Input data layout

Pass the directory that contains `participants.tsv` and the `derivatives` folder with `--data`:

```text
ds004504/
├── participants.tsv
└── derivatives/
    ├── sub-001/
    │   └── eeg/
    │       ├── sub-001_task-eyesclosed_eeg.set
    │       └── sub-001_task-eyesclosed_eeg.fdt
    ├── sub-002/
    │   └── eeg/
    │       ├── sub-002_task-eyesclosed_eeg.set
    │       └── sub-002_task-eyesclosed_eeg.fdt
    └── ...
```

`participants.tsv` must contain `participant_id` and `Group` columns. The group labels expected by the script are `A` for AD, `F` for FTD, and `C` for healthy controls. Recordings must match the configured 500 Hz sampling rate and 19-channel montage. The script checks the expected participant IDs, recording files, sampling rate, and channel set before analysis.

## Running the analysis

Set `DATA_DIR` to the dataset directory described above.

### 1. Inspect the planned splits

```bash
DATA_DIR=/path/to/ds004504
.venv/bin/python leakfree_eeg.py plan --data "$DATA_DIR"
```

The split plan and run metadata are written under `revision_runs_tek_dosya/` next to the script. Review the generated `splits.json` before launching the full run.

### 2. Run the small check profile

```bash
.venv/bin/python leakfree_eeg.py run --profile check --data "$DATA_DIR"
```

The `check` profile uses a reduced participant sample, fewer folds, fewer clustering restarts, and smaller parameter searches. It checks that the pipeline can execute and produce outputs. **It is not a scientific analysis and its metrics must not be reported as study results.**

### 3. Run the full analysis

```bash
.venv/bin/python leakfree_eeg.py run --profile full --data "$DATA_DIR"
```

The full profile evaluates all three diagnostic pairs, all three holdout seeds (`42`, `123`, and `7`), three EEG representations, and four classifiers. For each pair and seed, it runs 10-fold outer CV and the held-out analyses. The outer training set contains participant-disjoint 5-fold inner CV. The held-out set contains six participants per task. For AD vs FTD, the held-out composition is four AD and two FTD participants; for AD vs HC and HC vs FTD it is three participants per group.

The four held-out strategies are:

1. `holdout` — select settings by inner CV across all development participants, estimate templates using all development participants, then evaluate on held-out participants.
2. `holdout_best_outer` — transfer templates and settings from the outer fold selected by outer-test accuracy.
3. `holdout_best_gev` — transfer templates and settings from the outer fold selected by training-set GEV.
4. `holdout_best_composite` — transfer templates and settings from the outer fold selected by the product of outer-test accuracy and training-set GEV.

For the three fold-transfer strategies, the selected fold supplies the templates, selected feature count, and classifier hyperparameters. The feature selector and classifier are then refitted using all development participants with those templates and settings. The held-out participants are excluded from template estimation, setting selection, and fitting.

### Optional GPU backend

```bash
.venv/bin/python leakfree_eeg.py run --profile full --backend gpu --data "$DATA_DIR"
```

Use this option only when the environment has a compatible NVIDIA GPU, driver, and CUDA 13 runtime. Otherwise, omit `--backend gpu` and use the CPU backend.

### Monitor a run

```bash
.venv/bin/python leakfree_eeg.py status --profile full --data "$DATA_DIR"
```

The analysis is checkpointed. If a run is interrupted, rerun the same `run` command with the same script, profile, backend, and input data. Completed verified units are reused and unfinished work resumes. Do not run two processes against the same run directory at once.

An individual outer evaluation can be run with `--unit`, for example:

```bash
.venv/bin/python leakfree_eeg.py run --profile full --data "$DATA_DIR" \
  --unit AF-42/outer-01/broad
```

This option is intended for an outer evaluation unit. A full run without `--unit` is required to execute the held-out stages and generate the complete report.

## Evaluation protocol

- The six held-out participants are separated before development and are not used to estimate templates or select model settings.
- Outer folds are created from participant IDs. All epochs from a participant remain in the same outer fold.
- Within each outer training set, stratified group 5-fold CV selects the feature count and classifier hyperparameter using mean inner-fold epoch accuracy.
- Microstate templates and data-dependent transforms are fitted using the corresponding training participants. For outer-fold testing, templates are re-estimated on all outer-training participants before refitting the feature selector and classifier.
- Each participant’s epoch-level classifier scores are averaged to obtain one participant-level score and prediction. The model-specific threshold is applied to this participant-level score.
- Epoch-level metrics are reported separately from participant-level metrics. For sensitivity, precision, and F1, the first diagnostic group in a pair is treated as the positive class.

The full profile fixes the microstate cluster count at `K = 4`, uses five narrow bands (delta, theta, alpha, beta, and gamma), and includes a separate 1–40 Hz broadband microstate analysis. Temporal smoothing and minimum-duration pruning are not applied in the current analysis.

## Outputs

Each run is stored under a directory of the form:

```text
revision_runs_tek_dosya/<profile>-<run-signature>/
```

Important outputs in the `report/` subdirectory include:

- `participant_predictions.csv.gz` — participant-level scores, predictions, and observed labels.
- `participant_metrics_and_confusion.csv` — participant-level metrics and confusion-matrix counts.
- `segment_accuracy.csv` and `segment_accuracy_by_fold.csv` — epoch-level metrics.
- `holdout_strategy_comparison.csv` — held-out metrics for the full-development refit and three fold-transfer strategies.
- `paired_differences.csv` — paired participant-level feature-set comparisons with bootstrap intervals.
- `feature_frequency.csv.gz` and `selected_rf_features.csv.gz` — feature selection summaries.
- `participant_balanced_accuracy.pdf`, `holdout_confusion_*.pdf`, and other PDF figures — report visualizations.
- `provenance.json` and `splits.json` — configuration, software/input hashes, and participant split manifests.

The report directory includes a `complete.json` integrity manifest. Preserve the run directory when sharing results so that reported tables can be traced to their configuration and source files.

## Reproducibility and interpretation

The three holdout seeds reproduce the specified participant splits. They do not represent three independent external cohorts, and participants may recur across seeds. The six-person held-out samples are small, so participant-level estimates have substantial uncertainty. These results assess generalization to held-out participants from this dataset. They do not establish external-cohort validation or clinical diagnostic utility.

Do not interpret a selected outer-fold score as an unbiased outer-CV estimate when the fold was selected using its test accuracy. The independently held-out participants provide the evaluation of the selected transfer procedure.

## Citation

Please cite the OpenNeuro `ds004504` dataset and the associated manuscript when using this code or its results. This work is under review, and the paper link will be added after all the required processes have been done.

## License

Add the repository license and any dataset-specific attribution terms before public release.

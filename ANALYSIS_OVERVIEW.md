# Analysis Overview

## Purpose

This analysis asks how EEG microstate and conventional features classify participants whose recordings were not used to develop the evaluated model. Its purpose is to make the participant-level evaluation procedure explicit and to assess the transfer of learned microstate representations to held-out participants. The analysis is not designed to maximize accuracy or to establish clinical diagnostic utility.

The dataset contains resting-state EEG from participants with Alzheimer’s disease (AD), frontotemporal dementia (FTD), and healthy controls (HC). The script evaluates the three pairwise tasks: AD vs HC, AD vs FTD, and HC vs FTD.

## At a glance

The workflow first reserves six participants for a held-out evaluation. The remaining participants form the development cohort. Nested cross-validation estimates performance within that cohort, while a separate transfer stage evaluates the selected pipeline on the reserved participants.

```mermaid
flowchart TB
    A[Preprocessed EEG recordings] --> B[Participant-level split]
    B --> C[Development cohort]
    B --> H[Held-out participants]

    subgraph DEV[Development and nested cross-validation]
        direction TB
        C --> D[10 outer folds]
        D --> E[Within each outer training set: 5-fold inner CV]
        E --> F[Select feature count and classifier settings]
        F --> G[Refit using all outer-training participants]
        G --> I[Outer-test predictions]
        I --> J[Out-of-fold development performance]
    end

    J --> K[Select a source fold for transfer]
    K --> L[Transfer its templates and selected settings]
    L --> M[Refit feature selector and classifier on all development participants]
    H --> N[Evaluate held-out participants]
    M --> N
    N --> O[Average epoch scores per participant and report metrics]
```

## 1. Reserve participants for the final evaluation

For each diagnostic pair and holdout seed, six participants are set aside before model development. The held-out group contains three participants from each group for AD vs HC and HC vs FTD. For AD vs FTD, it contains four AD and two FTD participants. These recordings do not take part in cross-validation, template estimation, source-fold selection, feature selection, or classifier fitting.

The three seeds reproduce the prespecified participant splits. They are repeated splits from the same dataset, not three independent external cohorts. Participants can appear in the held-out group for more than one seed.

## 2. Run nested cross-validation in the development cohort

The development cohort is evaluated with 10-fold outer cross-validation. Each outer fold holds out participants for testing while the remaining participants are used for model development. All epochs from a participant stay together in a fold.

Within each outer-training set, 5-fold stratified group cross-validation selects the feature count and classifier hyperparameter. In each inner fold, microstate templates and data-dependent transformations are estimated from the inner-training participants. The fixed templates are applied to the corresponding inner-validation data. Candidate settings are compared using mean inner-fold epoch accuracy.

After inner-CV selection, the pipeline for that outer fold is refitted. New microstate templates are estimated from all outer-training participants. The feature selector and classifier are fitted on those participants using the settings selected by inner CV. The outer-test participants are then scored once by that fitted pipeline. Repeating this process across the 10 outer folds gives out-of-fold predictions for the development cohort.

The five inner-fold template sets are used to evaluate candidate settings. They are not selected as the outer-fold templates. The outer-fold templates are estimated again from the full outer-training set.

## 3. Transfer a selected outer-fold representation to the held-out participants

For the fold-transfer analyses, the script selects a source outer fold using one of three criteria:

- **Best Accuracy** selects the fold with the highest reference-model outer-test epoch accuracy.
- **Best GEV** selects the fold with the highest template-fit GEV measured on its training EEG.
- **Best Composite** selects the fold with the highest product of outer-test accuracy and training-set GEV.

The selected fold supplies its microstate templates, selected feature count, and classifier hyperparameters. The templates are kept fixed while features are extracted from all development participants and the held-out participants. The feature selector and classifier are then fitted again using all development participants. The held-out participants are evaluated only after this development-stage fitting is complete.

Best Accuracy and Best Composite use outer-test accuracy to select the source fold. Their selected fold’s outer-test score is therefore part of the selection process and should not be interpreted as an independent performance estimate. Best GEV selects using training-set template fit. The final held-out participants are excluded from all three source-fold selection rules.

## 4. Compare with a full-development refit

The script also includes a separate held-out strategy that does not transfer templates from one outer fold. It runs inner cross-validation over the full development cohort to select settings, estimates new templates using all development participants, refits the feature selector and classifier, and evaluates the result on the same held-out participants. This provides a comparison with the fold-transfer strategies.

## 5. Produce participant-level predictions

The classifiers produce a score for each EEG epoch. For participant-level evaluation, the script averages the epoch scores within each participant and applies the model-specific decision threshold to obtain one prediction per person. It reports epoch-level metrics separately. Participant-level confusion matrices, accuracy, balanced accuracy, AUC, and uncertainty estimates are included in the outputs.

## Interpretation

The held-out analysis estimates performance on participants excluded from model development within this dataset. Because each held-out group contains only six participants, its participant-level metrics are uncertain. The analysis does not constitute external-cohort validation and does not establish clinical diagnostic utility.

For installation, data layout, commands, monitoring, and output filenames, see [`README.md`](README.md).

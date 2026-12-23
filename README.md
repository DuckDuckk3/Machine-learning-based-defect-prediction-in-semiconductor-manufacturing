# Machine learning-based defect prediction in semiconductor manufacturing

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.2%2B-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1%2B-189AB4)
![imbalanced-learn](https://img.shields.io/badge/imbalanced--learn-0.12%2B-4B8BBE)
![SHAP](https://img.shields.io/badge/SHAP-0.45%2B-FF4B4B)
![Google Colab](https://img.shields.io/badge/Google%20Colab-CPU%20ready-F9AB00?logo=googlecolab&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20SECOM-2E7D32)
![DOI](https://img.shields.io/badge/DOI-10.24432%2FC54305-0052CC)
![Validation](https://img.shields.io/badge/Validation-Chronological-6A1B9A)
![Task](https://img.shields.io/badge/Task-Binary%20classification-37474F)

Reproducible end-to-end experimental pipeline evaluating **Random Forest**, **XGBoost**, and **Multi-Layer Perceptron (MLP)** on the UCI SECOM semiconductor manufacturing dataset under strict leakage-free preprocessing and chronological validation.

---

## Table of contents

- [Project scope and research questions](#project-scope-and-research-questions)
- [Dataset and verified statistics](#dataset-and-verified-statistics)
- [Experimental design](#experimental-design)
- [Project structure](#project-structure)
- [Local setup (Windows, Linux, and macOS)](#local-setup-windows-linux-and-macos)
- [Running on Google Colab](#running-on-google-colab)
- [Command line options](#command-line-options)
- [Expected log messages and warnings](#expected-log-messages-and-warnings)
- [Generated outputs](#generated-outputs)
- [Leakage prevention and methodology notes](#leakage-prevention-and-methodology-notes)
- [Troubleshooting](#troubleshooting)
- [References and citation](#references-and-citation)
- [Suggested GitHub topics](#suggested-github-topics)

---

## Project scope and research questions

This repository studies **manufacturing quality prediction** (predicting final electrical test PASS or FAIL outcomes from inline sensor readings). It does not address sensor malfunction detection or predictive equipment maintenance.

The pipeline is structured around five research questions:

1. **RQ1 (baseline comparison):** How do Random Forest, XGBoost, and MLP compare on high-dimensional semiconductor process telemetry without resampling?
2. **RQ2 (class imbalance):** How do class weighting and SMOTE affect FAIL recall, precision, false positive rate, and F2 compared to no resampling?
3. **RQ3 (feature selection):** Can train-only correlation pruning and mutual information selection reduce dimensionality while maintaining competitive PR-AUC and ROC-AUC?
4. **RQ4 (temporal generalization):** How large is the optimism gap between random stratified cross-validation and chronological evaluation, and how severe are covariate shift and concept drift?
5. **RQ5 (model interpretation):** Which anonymized sensors contribute most to predicted failure risk via SHAP (tree models) or permutation importance (MLP), without causal over-interpretation?

---

## Dataset and verified statistics

Download the official dataset from the UCI Machine Learning Repository:

- **Source:** https://archive.ics.uci.edu/dataset/179/secom
- **DOI:** https://doi.org/10.24432/C54305

Place these three extracted files inside `data/raw/`:

- `secom.data`
- `secom_labels.data`
- `secom.names`

Verified schema and class statistics from `src/data_loader.py`:

| Property | Value |
|---|---|
| Observations | 1,567 |
| Raw sensor features | 590 (`Sensor_001` to `Sensor_590`) |
| PASS (`-1` mapped to `0`) | 1,463 (93.36%) |
| FAIL (`+1` mapped to `1`) | 104 (6.64%) |
| Missing cells | 4.54% |
| Constant features (full dataset) | 116 |
| Chronological validation slice FAIL count (10%) | 2 (triggers warning) |

All three raw files are ignored by `.gitignore` and must be downloaded separately or uploaded to Google Drive when running on Colab.

---

## Experimental design

| Stage | Script or output tag | Description |
|---|---|---|
| Stage 1 | EDA | Dataset verification, missingness audit, constant and near-constant feature detection, correlation pairs (`|r| >= 0.95`), weekly and monthly fail rates |
| Stage 2 | Preprocessing sensitivity | Compares missingness cutoffs (`20%`, `40%`, `50%`), `median` vs `mean` imputation, and optional `MissingIndicator` columns using XGBoost |
| Stage 3 | Chronological split | Splits data by timestamp into 70% development (`60%` train + `10%` validation slice) and untouched 30% future hold-out |
| EXP1 | Baseline models | Default Random Forest, XGBoost, and MLP with no resampling evaluated at threshold `0.5` |
| EXP2 | Imbalance strategies | Compares `none`, `class_weight` (Random Forest and XGBoost only), and `smote` (all three models) using out-of-fold F2 threshold calibration |
| EXP3 | Feature selection | Evaluates full retained feature set vs `corr95 + mutual_info` with `k` in `[15, 30, 50, 100]` |
| Stage 7 | Controlled tuning | 4-config grid search per model using `TimeSeriesSplit(4)` optimizing PR-AUC (Average Precision) |
| EXP4 | Temporal vs random | Compares 5-block rolling-origin evaluation inside the 70% window against `5x5` repeated stratified CV (Friedman and Wilcoxon tests with Bonferroni correction), plus KS and PSI covariate shift and Wald interaction concept drift test |
| Final hold-out | Untouched 30% test | Evaluates the final calibrated pipelines once with Hanley-McNeil AUC SE, 2,000-iteration paired bootstrap AUC differences, and hypergeometric triage benchmark vs random inspection |
| EXP5 | Interpretation | Selects one winner via pre-specified rolling-origin criteria; runs SHAP `TreeExplainer` (global bar, beeswarm, local FAIL and PASS cases) for tree models or permutation importance for MLP |

---

## Project structure

```text
SECOM-Defect-Prediction/
├── data/
│   ├── raw/                  # Place secom.data, secom_labels.data, secom.names here
│   └── processed/            # Saved split indices (split_indices.npz)
├── notebooks/                # Six stage-aligned notebooks generated by create_notebooks.py
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_imbalance_experiments.ipynb
│   ├── 05_feature_selection.ipynb
│   └── 06_model_interpretation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py             # Paths, thresholds, split ratios, random seeds
│   ├── data_loader.py        # Raw loader, label mapping, timestamp parsing and sorting
│   ├── eda.py                # Stage 1 audit tables and diagnostic plots
│   ├── preprocessing.py      # Leak-free SECOMPreprocessor transformer
│   ├── splitting.py          # Chronological, rolling-origin, and random stratified splits
│   ├── models.py             # Library wrappers (RF, XGBoost, MLP), pipelines, tuning grids
│   ├── evaluation.py         # Metrics, F2 threshold, bootstrap, hypergeometric, KS, PSI, drift
│   ├── feature_selection.py  # Train-only TopKFeatureSelector (MI or RF importance)
│   ├── interpretation.py     # SHAP TreeExplainer and permutation importance
│   └── visualization.py      # Publication-ready white-background matplotlib and seaborn plots
├── results/
│   ├── figures/              # Saved PNG plots (220 dpi)
│   ├── tables/               # Saved CSV and JSON experimental artifacts
│   └── models/               # Saved joblib pipelines
├── create_notebooks.py       # Generates the 6 review notebooks in notebooks/
├── run_all.py                # Main end-to-end training and evaluation entrypoint
├── requirements.txt
├── .gitignore
└── README.md
```

Note: `create_notebooks.py` builds notebooks that inspect and display the tables generated by `run_all.py`. Always execute `run_all.py` before opening notebooks `03` through `06`.

---

## Local setup (Windows, Linux, and macOS)

### Requirements

- Python 3.10 or newer (recommended)
- `pandas >= 2.2.0` (required for monthly resampling with `"ME"`)
- CPU runtime is sufficient (no GPU required for 1,567 rows)

### Windows (PowerShell)

```powershell
cd SECOM-Defect-Prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 1. Verify raw files exist in data\raw\
Get-ChildItem data\raw

# 2. Run the full experimental pipeline
python -u run_all.py --tuning-mode dev_rolling_cv

# 3. Generate stage notebooks (optional, can run before or after step 2)
python create_notebooks.py
```

### Linux and macOS

```bash
cd SECOM-Defect-Prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

ls -la data/raw
python -u run_all.py --tuning-mode dev_rolling_cv
python create_notebooks.py
```

---

## Running on Google Colab

Upload the entire `SECOM-Defect-Prediction/` folder (including `data/raw/` containing the three UCI files) to Google Drive, then open a new Colab notebook using a standard **CPU** runtime and execute the cells below.

### Cell 1: mount Google Drive and move into project directory

```python
from google.colab import drive
drive.mount("/content/drive")

%cd /content/drive/MyDrive/SECOM-Defect-Prediction
!ls -la
!ls -la data/raw
```

Verify that `secom.data`, `secom_labels.data`, and `secom.names` all appear in `data/raw`.

### Cell 2: install missing packages and verify versions

```python
!pip install -q imbalanced-learn shap "pandas>=2.2.0"

import pandas as pd, sklearn, xgboost, imblearn, shap
print("pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("xgboost:", xgboost.__version__)
print("imbalanced-learn:", imblearn.__version__)
print("shap:", shap.__version__)
```

If `pandas` was upgraded during this cell, restart the Colab runtime before running cell 3.

### Cell 3: execute the full pipeline

```python
!python -u run_all.py --tuning-mode dev_rolling_cv
```

The `-u` flag disables stdout buffering so each stage prints immediately. Wait until the final line prints `Completed all stages. Tables saved to ..., figures to ...`.

### Cell 4: generate review notebooks and check outputs

```python
!python create_notebooks.py
!ls -lh results/tables
!ls -lh results/figures
!ls -lh results/models
```

### Cell 5: download all outputs as a zip archive (optional)

```python
!zip -r secom_results.zip results/tables results/figures results/models
from google.colab import files
files.download("secom_results.zip")
```

To run the generated notebooks inside `notebooks/` directly on Colab, add a first cell setting `%cd /content/drive/MyDrive/SECOM-Defect-Prediction/notebooks` so `Path.cwd().parent` resolves `src/` correctly.

---

## Command line options

```bash
python -u run_all.py --tuning-mode dev_rolling_cv
```

| Flag | Choices | Default | Behavior |
|---|---|---|---|
| `--tuning-mode` | `dev_rolling_cv`, `val_slice` | `dev_rolling_cv` | `dev_rolling_cv` calibrates the F2 decision threshold using out-of-fold `TimeSeriesSplit(5)` predictions inside the 70% development window and refits on the full 70% before testing once on the 30% future hold-out. `val_slice` calibrates the F2 threshold on the single chronological 10% slice (only 2 FAIL rows). |

When comparing both modes, back up `results/` between runs because running `run_all.py` again overwrites files with the same names:

```bash
cp -r results results_dev_rolling_cv
python -u run_all.py --tuning-mode val_slice
```

---

## Expected log messages and warnings

During a normal run, you will see:

```text
[Stage 1] Loading and verifying SECOM dataset...
Verified 1567 rows x 590 features | PASS=1463 | FAIL=104 (6.64%) | Missing=4.54% | Constant=116
[Stage 3] Building chronological splits...
WARNING: Validation slice has only 2 FAIL observations (< 10). Single-slice tuning and F2 threshold selection have high variance; use dev_rolling_cv out-of-fold calibration inside the 70% development window while keeping the 30% hold-out untouched.
[Stage 2] Preprocessing sensitivity analysis (imputation, indicators, missingness thresholds)...
[EXP1] Baseline model comparison (no resampling, default configs)...
[EXP2] Class imbalance strategies (No resampling vs Class weighting vs SMOTE)...
```

- The `WARNING` in Stage 3 is intentional and does **not** indicate an error or crash. It documents why `dev_rolling_cv` is the default calibration mode.
- Stages `[EXP2]`, `[EXP3]`, `[Stage 7]`, and `[EXP4]` take the longest on CPU because they fit cross-validated pipelines with `SMOTE`, `RandomForest`, `XGBoost`, and `MLP` across multiple folds and repeats.

---

## Generated outputs

### Tables and JSON logs (`results/tables/`)

- `software_versions.json`: exact Python, OS, and library versions used
- `stage1_dataset_summary.csv`, `stage1_dataset_summary.json`, `stage1_feature_audit.csv`
- `stage1_high_corr_pairs_r95.csv`, `stage1_monthly_distribution.csv`, `stage1_weekly_distribution.csv`
- `stage2_preprocessing_sensitivity.csv`
- `stage3_chronological_split_summary.csv`
- `exp1_baseline_comparison.csv`
- `exp2_imbalance_experiments.csv`
- `exp3_feature_selection.csv`
- `stage7_tuning_search_log.csv`, `stage7_selected_configs.json`
- `exp4_rolling_origin_results.csv`, `exp4_random_vs_temporal_summary.csv`, `exp4_random_holdout_benchmark.csv`
- `exp4_statistical_tests.json`, `exp4_covariate_shift_ks_psi.csv`, `exp4_drift_decomposition_summary.json`
- `exp4_temporal_top_feature_stability.csv`
- `final_chronological_holdout_results.csv`, `final_holdout_paired_bootstrap.csv`
- `exp5_interpretation_summary.json`
- `exp5_shap_global_importance.csv`, `exp5_local_explanation_highest_risk_fail.csv`, `exp5_local_explanation_highest_risk_pass.csv` (when Random Forest or XGBoost wins), or `exp5_permutation_importance.csv` (when MLP wins)

### Figures (`results/figures/`)

- `stage1_class_distribution.png`, `stage1_missingness.png`, `stage1_feature_distributions.png`, `stage1_correlation_heatmap.png`, `stage1_temporal_fail_rate.png`
- `exp1_roc_pr_curves.png`, `exp1_confusion_matrices.png`
- `exp3_feature_selection_curve.png`
- `exp4_rolling_origin_auc.png`, `exp4_covariate_shift_psi.png`
- `final_holdout_roc_pr.png`, `final_holdout_confusion_matrices.png`
- `exp5_shap_global_bar.png`, `exp5_shap_beeswarm.png`, `exp5_local_highest_risk_fail.png`, `exp5_local_highest_risk_pass.png` (tree winner), or `exp5_permutation_bar.png` (MLP winner)

### Trained models (`results/models/`)

- `final_randomforest.joblib`
- `final_xgboost.joblib`
- `final_mlp.joblib`

---

## Leakage prevention and methodology notes

- All missingness filtering, imputation, constant-feature removal, correlation pruning, feature scaling (`MLP` only), `TopKFeatureSelector`, and `SMOTE` resampling are wrapped inside `imblearn.pipeline.Pipeline` and fitted strictly on training partitions or folds.
- `scikit-learn` `MLPClassifier` does not natively support `class_weight`, so `EXP2` evaluates `none` and `smote` for MLP and `none`, `class_weight`, and `smote` for Random Forest and XGBoost.
- For `RandomForest` and `XGBoost`, features are not scaled before `SMOTE`, which can affect neighbor distances across mixed-scale sensors; for `MLP`, `early_stopping=True` carves an internal validation split from post-`SMOTE` training data. Both behaviors are noted as methodological limitations in reporting.
- The 30% future chronological hold-out (`test_30pct`) is untouched during preprocessing choices, imbalance selection, hyperparameter tuning, and F2 threshold optimization.
- All outputs report `RANDOM_STATE = 42` for reproducibility.

---

## Troubleshooting

- **`FileNotFoundError: Missing SECOM raw files`**: Confirm `secom.data` and `secom_labels.data` are placed directly inside `data/raw/` (not inside a nested subfolder).
- **`ValueError: Invalid frequency: ME`**: Upgrade `pandas` to version `2.2.0` or newer (`pip install --upgrade "pandas>=2.2.0"`), then restart the notebook or terminal.
- **`ModuleNotFoundError: No module named 'src'`**: Run scripts from the project root (`SECOM-Defect-Prediction/`), or ensure `Path.cwd().parent` points to the root when running notebooks inside `notebooks/`.
- **Slow runtime during `[EXP2]` or `[EXP4]`**: Normal on CPU because of nested temporal CV, `5x5` stratified CV, and `MLP` training loops. Confirm CPU usage is active rather than killing the process early.
- **Overwritten results**: Back up `results/` before changing `--tuning-mode` or modifying `src/config.py`.

---

## References and citation

Dataset citation:

- McCann, M., and Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305

Related literature referenced in the research report:

- Salem, M., Taheri, S., and Yuan, J. S. (2018). An experimental evaluation of fault diagnosis from imbalanced and incomplete data for smart semiconductor manufacturing. *Big Data and Cognitive Computing*, 2(4), 30. https://doi.org/10.3390/bdcc2040030
- Park, S., et al. (2024). Imbalanced data handling and scaling combinations on SECOM semiconductor manufacturing data. *Sensors*, 24(17), 5461. https://doi.org/10.3390/s24175461
- Allahverdi, and Akbarzadeh (2026). Temporal evaluation, distribution shift, and F2 screening on SECOM. *Journal of Engineering and Applied Science*, 73:507. https://doi.org/10.1186/s44147-026-01371-2

---

## Suggested GitHub topics

When publishing this repository on GitHub, add these topics under **About → Settings → Topics**:

`machine-learning`, `semiconductor-manufacturing`, `secom`, `defect-prediction`, `imbalanced-learning`, `smote`, `random-forest`, `xgboost`, `mlp`, `shap`, `temporal-validation`, `data-drift`, `scikit-learn`, `google-colab`

# AIS FLOW Research Code

This repository contains the Python implementation for AIS FLOW, a tabular machine learning workflow for predicting 90 day functional prognosis after acute ischemic stroke from seven admission variables. The code loads the cohort table, standardizes the selected variables, learns a VIME representation, trains a LightGBM classifier, reports evaluation metrics, and saves the trained LightGBM classifier.

## Repository Layout

`src/ais_flow/second-select-7.csv`

Synthetic example cohort file used to demonstrate the manuscript code.

`run_experiment.py`

Main command line entry point.

`src/ais_flow/config.py`

Default VIME and LightGBM settings.

`src/ais_flow/data.py`

CSV and Excel loading, label detection, feature selection, standardization, and train test split.

`src/ais_flow/vime.py`

VIME encoder, mask estimator, feature estimator, predictor, and training loops.

`src/ais_flow/classifiers.py`

LightGBM training and evaluation wrapper.

`src/ais_flow/experiments.py`

Single experiment orchestration and LightGBM classifier saving.

`src/ais_flow/metrics.py`

AUC, AUPR, accuracy, sensitivity, specificity, precision, F1, and MCC calculation.

## Data

The default dataset is `src/ais_flow/second-select-7.csv`, which contains 800 synthetic samples and 8 columns. It is provided only to demonstrate that the repository can run end to end. No real patient records are included. The seven model inputs are `NIHSS`, `FR-CRP`, `Lym-Z`, `ALT`, `SIRI`, `AISI`, and `IBI`. The label column is `Prognosis`, where the manuscript defines the positive class as unfavorable 90 day functional outcome.

## Environment Setup

Create and activate a Python environment, then install the required packages.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Quick Verification

Run a short verification pass on the synthetic example cohort file. This command uses reduced VIME epochs and the fixed LightGBM classifier.

```bash
python run_experiment.py --smoke-test
```

Successful execution creates result CSV files and `lightgbm_classifier.joblib` under `results/smoke_test`.

## Main Manuscript Run

Run the default AIS FLOW pipeline with the fixed VIME settings and the fixed LightGBM classifier.

```bash
python run_experiment.py
```

This is equivalent to:

```bash
python run_experiment.py --labeled-data src/ais_flow/second-select-7.csv --label-column Prognosis --feature-columns NIHSS,FR-CRP,Lym-Z,ALT,SIRI,AISI,IBI
```

The fixed VIME settings are `p_m=0.4`, `alpha=1.0`, `beta=1.0`, `K=3`, `hidden_dim=256`, `latent_dim=64`, `pretrain_epochs=100`, `semisup_epochs=50`, and `feature_mode=concat`.

The fixed LightGBM settings are stored in `src/ais_flow/config.py`.

## Outputs

Each run writes a combined CSV file and a saved LightGBM classifier file. The classifier file is named `lightgbm_classifier.joblib`. The metrics are AUC, AUPR, ACC, Sen, Spe, Pre, F1, and MCC.

## Reproducibility Notes

The code sets Python, NumPy, and PyTorch seeds to 42 by default, uses a stratified 80 percent training and 20 percent test split, and runs on CPU by default for reproducibility across reviewer environments. If a GPU run is desired, set `USE_CPU_ONLY = False` in `src/ais_flow/config.py`.

## Citation Context

This repository implements the computational workflow described in the AIS FLOW manuscript. The original method components are ReliefF feature selection, VIME tabular representation learning, and LightGBM classification. The released dataset file contains synthetic example values for the seven selected predictors, so the repository focuses on VIME representation learning, LightGBM classifier training, model saving, and metric reporting.

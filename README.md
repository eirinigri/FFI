# FFI: Personality Detection from Speech

This repository contains the reproducible pipeline for the FFI thesis project on
audio-only apparent personality prediction from the ChaLearn First Impressions
V2 dataset. The core workflow uses `openSMILE` eGeMAPSv02 functionals as input,
one `CatBoostRegressor` per trait, and split conformal prediction for calibrated
uncertainty intervals.

## Environment

Install the Python dependencies listed in [requirements.txt](/Users/pswmi64/Desktop/kaf10/FFI/requirements.txt).

Typical setup:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The project expects the official `training/`, `validation/`, and `testing/`
folders to exist under the repo root when feature extraction is run.

## Canonical Workflow

### 1. Extract features

```bash
python extract_features.py --data_dir . --output features.csv
```

This creates `features.csv`, containing:

- `88` eGeMAPSv02 functionals
- `file`
- `split`
- five target columns: `target_openness`, `target_conscientiousness`,
  `target_extraversion`, `target_agreeableness`, `target_neuroticism`

### 2. Train, evaluate, calibrate, and export thesis outputs

```bash
python train_catboost.py --features features.csv --model_dir models --cv_folds 5
```

This is the main reproducibility entrypoint. It performs:

- 5-fold CV on the official training split
- final CatBoost training with validation-set early stopping
- test-set evaluation for all five traits
- constant conformal calibration and evaluation
- adaptive conformal calibration and evaluation using CatBoost virtual ensembles
- lightweight baselines (`DummyRegressor` mean and `Ridge`)
- plot generation and CSV/JSON export

Useful optional flags:

```bash
python train_catboost.py --skip_baselines
python train_catboost.py --comparison_output custom_model_comparison.csv
```

### 3. Predict on a single audio clip

```bash
python predict.py testing/b8GPFr11adA.003.wav --model_dir models --method adaptive
```

This prints trait scores and conformal intervals when the conformal configs are
present in `models/`.

### 4. Generate dataset challenge plots

```bash
python dataset_challenges.py --input features.csv
```

This writes publication-style dataset diagnostics to `challenge_plots/`.

## Main Artifacts

After a successful training run, the following files are the key outputs:

- `models/training_results.csv`
  CatBoost test-set metrics per trait (`CCC`, `RMSE`, `MAE`, `R^2`)
- `models/conformal_evaluation.csv`
  Constant and adaptive conformal metrics per trait (`coverage`, `mean_width`,
  `median_width`, `SSC`) plus calibration notes
- `models/baseline_results.csv`
  Test-set metrics for `DummyMean` and `Ridge`
- `models/model_comparison.csv`
  Combined comparison table for CatBoost and baselines
- `models/catboost_learning_history.csv`
  Per-iteration train/validation RMSE for each trait model
- `models/run_summary.json`
  Reproducibility metadata, split sizes, trait label mapping, and calibration note
- `models/conformal_config.json`
  Constant conformal calibration state
- `models/adaptive_conformal_config.json`
  Adaptive conformal calibration state
- `models/plots/`
  Thesis-ready visual outputs including CV plots, scatter plots, feature
  importances, residual diagnostics, interval diagnostics, baseline
  comparison charts, and run-process figures such as learning curves and early
  stopping summaries

## Trait Naming

The dataset column remains `neuroticism` for compatibility with the existing
features and scripts. In thesis-facing outputs, the label is rendered as
`Non-Neuroticism` to reflect that the ChaLearn labels were inverted so that
higher values correspond to lower neuroticism.

## Known Limitations

- The official validation split is reused for CatBoost early stopping and for
  conformal calibration in this version.
- The project is intentionally audio-only and does not use the visual or text
  modalities available in First Impressions V2.
- The target labels reflect apparent personality judgments and may encode
  demographic and perceptual biases present in the original annotation process.

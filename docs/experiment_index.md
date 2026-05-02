# Experiment Index

## Main thesis model

- Script: `scripts/train_catboost.py`
- Outputs:
  - `results/main_models/`
  - `models/final_catboost/`
  - `models/residual_models/`
  - `figures/model_results/`

## Dataset challenge analysis

- Script: `scripts/dataset_challenges.py`
- Outputs:
  - `figures/dataset_challenges/`

## Tabular baseline comparison

- Script: `scripts/train_tabular_model_baselines.py`
- Outputs:
  - `results/tabular_baselines/`
  - selected plots in `figures/model_results/`

## Multitask baseline comparison

- Script: `scripts/train_multitask_baselines.py`
- Outputs:
  - `results/multitask/`
  - selected plots in `figures/model_results/`

## Reviewer-facing robustness checks

- Script: `scripts/robustness_checks.py`
- Outputs:
  - `results/robustness/`
  - selected plots in `figures/model_results/`

# Reproducibility

## Core commands

Feature extraction:

```bash
python scripts/extract_features.py \
  --data_dir data/splits \
  --output data/processed/features.csv
```

Main CatBoost pipeline:

```bash
python scripts/train_catboost.py \
  --features data/processed/features.csv \
  --model_dir models/final_catboost \
  --residual_dir models/residual_models \
  --results_dir results/main_models \
  --plots_dir figures/model_results
```

Dataset challenge plots:

```bash
python scripts/dataset_challenges.py \
  --input data/processed/features.csv \
  --output_dir figures/dataset_challenges
```

Robustness checks:

```bash
python scripts/robustness_checks.py \
  --features data/processed/features.csv \
  --model_dir models/final_catboost \
  --output_dir results/robustness
```

## Main outputs

- `results/main_models/training_results.csv`
- `results/main_models/conformal_evaluation.csv`
- `results/robustness/model_ci_summary.csv`
- `results/robustness/error_by_label_band.csv`
- `figures/model_results/`

## Notes

- The repository is organized for reviewer readability first.
- Some archived run-specific artifacts live under `models/archived_runs/`.

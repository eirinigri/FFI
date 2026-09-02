# Tabular Baseline Notes

## Compared Models
- Single-task CatBoost (current thesis baseline)
- Single-task XGBoost
- Single-task TabPFN regressor

## Experimental Setup
- Features: 88-dimensional eGeMAPSv02 utterance-level vectors from `data/processed/features.csv`.
- Official split: 6,000 training / 2,000 validation / 2,000 testing.
- Metrics: CCC, RMSE, MAE, R^2 on the official test split.
- Validation split used only for early stopping in CatBoost and XGBoost.

## Macro CCC Ranking
1. SingleTaskCatBoost: 0.448
2. SingleTaskXGBoost: 0.440

## Skipped Models
- SingleTaskTabPFN: TabPFN requires a one-time license acceptance to download

## Interpretation
- If XGBoost ties or beats CatBoost, the gain likely comes from a different tree-growing and regularization profile rather than from a different feature representation.
- If TabPFN is competitive, it suggests that this dataset lies in a regime where modern tabular foundation models are genuinely worth considering.
- If CatBoost remains strongest, the result supports keeping the current thesis model as the main baseline and treating the new models as informative but not superior alternatives.

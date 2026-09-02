# Multitask Baseline Notes

## Hypothesis
The First Impressions labels exhibit strong shared structure, so a joint model may exploit cross-trait information more effectively than five independent regressors.

## Experimental Setup
- Features: 88-dimensional eGeMAPSv02 utterance-level vectors from `data/processed/features.csv`.
- Official split: 6,000 training / 2,000 validation / 2,000 testing.
- Compared models: single-task CatBoost, joint CatBoost (MultiRMSE), multitask MLP.
- Metrics: CCC, RMSE, MAE, R^2 on the test split.

## Headline Result
Joint CatBoost yields a mixed outcome: some shared structure is useful, but not enough to dominate the single-task baseline cleanly.
- Single-task CatBoost macro CCC: 0.448
- Joint CatBoost macro CCC: 0.443
- Multitask MLP macro CCC: 0.247

## Interpretation Guidance
- If joint CatBoost improves mostly on the most correlated traits, that supports the idea that the labels share a strong latent impression factor.
- If the gains are small or mixed, the result suggests that shared label correlation does not automatically translate into better multitask prediction from this compact acoustic representation.
- The MLP comparison is a lightweight cross-check; it is not a tuned deep-learning benchmark.

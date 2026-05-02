# Multitask Baseline Notes

This branch explores one focused question: can a single joint model improve on the existing five independent apparent-personality regressors?

## Hypothesis

The First Impressions trait labels are strongly correlated and appear to share a dominant latent "general impression" factor. A multitask model might exploit that shared structure more effectively than five separate regressors.

## Experimental Setup

- Features: 88-dimensional eGeMAPSv02 utterance-level vectors from `data/processed/features.csv`
- Official split: 6,000 training / 2,000 validation / 2,000 testing
- Compared models:
  - `SingleTaskCatBoost`
  - `JointCatBoost` with `loss_function="MultiRMSE"`
  - `MultitaskMLP` using scikit-learn
- Metrics: CCC, RMSE, MAE, and `R^2` on the test split
- Output package: `results/multitask/`

## Headline Result

The joint CatBoost model produces a mixed result rather than a clear improvement.

- `SingleTaskCatBoost` macro CCC: `0.448`
- `JointCatBoost` macro CCC: `0.443`
- `MultitaskMLP` macro CCC: `0.247`

Joint CatBoost slightly improves `Extraversion` and `Agreeableness`, but it underperforms the single-task reference on `Openness`, `Conscientiousness`, and `Non-Neuroticism`. That pattern suggests the shared label structure is real, but it does not automatically translate into better joint prediction with this compact acoustic representation.

## Interpretation Guidance

- If a trait improves under the joint model, that likely reflects shared supervision from the common latent impression factor.
- If macro performance stays flat or drops, the branch supports a more cautious conclusion: correlated labels do not guarantee that multitask learning will outperform well-tuned single-task CatBoost on tabular acoustic features.
- The MLP is a lightweight cross-check rather than a tuned deep-learning benchmark, so its main role is to test whether "joint supervision helps at all" rather than to be a production candidate.

# FFI – Personality Prediction from Speech (Copilot Rules)

## Project Overview
This project predicts Big-5 personality traits (**Openness, Conscientiousness, Extraversion, Agreeableness, Neuroticism**) from speech audio using acoustic features extracted with OpenSMILE and CatBoost gradient-boosted regression models. It is based on the SSPNet Speaker Personality Corpus and follows the methodology described in the TAFFC 2015 paper on computational paralinguistics.

## Pipeline
1. **Feature extraction** (`extract_features.py`) — OpenSMILE eGeMAPSv02 → 88 functional features per .wav file
2. **Model training** (`train_catboost.py`) — 5 separate CatBoost regressors (one per trait), 5-fold CV, RMSE loss, CCC evaluation
3. **Inference** (`predict.py`) — Load trained `.cbm` models, extract features from new audio, predict all 5 traits
4. **Presentation** (`create_ppt.py`) — Auto-generate a PowerPoint summarising the pipeline and results

## Tech Stack & Environment
- **Language:** Python 3.13
- **Virtual env:** `ppt_venv/` (local venv, already created)
- **Key packages:** `opensmile`, `catboost`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `python-pptx`, `xlsxwriter`, `tqdm`, `joblib`
- **Requirements file:** `requirements.txt`

## Coding Conventions
- Use **snake_case** for all functions, variables, and file names.
- Top-level constants (e.g. `TRAITS`) are **UPPER_SNAKE_CASE**.
- Every Python file starts with a module-level docstring describing its purpose.
- Functions include a one-line docstring.
- Print diagnostics with tag prefixes: `[INFO]`, `[OK]`, `[WARN]`, `[ERROR]`.
- Wrap risky I/O in `try/except` and log errors rather than crashing.

## Data Layout
```
training/        # raw .wav audio + annotation_training.pkl
validation/      # raw .wav audio + annotation_validation.pkl
testing/         # raw .wav audio + annotation_test.pkl
feature_cache/   # per-split .pkl caches of extracted features
features.csv     # consolidated feature matrix (88 features + 5 targets + file + split)
test_features.csv
```

### CSV schema
| Column pattern | Meaning |
|---|---|
| 88 eGeMAPS columns (e.g. `F0semitoneFrom27.5Hz_sma3nz_amean`) | Acoustic features |
| `file` | Source .wav filename |
| `split` | `training` / `validation` / `testing` |
| `target_openness` … `target_neuroticism` | Continuous labels in [0, 1] |

## Model Details
- **Algorithm:** CatBoost Regressor (`catboost.CatBoostRegressor`)
- **Loss:** RMSE
- **Primary metric:** Concordance Correlation Coefficient (CCC) — always report this alongside MAE, RMSE, and R².
- **Hyperparameters:** `iterations=1000`, `learning_rate=0.05`, `depth=6`, `early_stopping_rounds=50`
- **CV hyperparameters:** `iterations=500`, `early_stopping_rounds=30`
- **Saved models:** `models/catboost_<trait>.cbm`
- **Results CSV:** `models/training_results.csv`

### Current Baseline Performance (validation)
| Trait | CCC | RMSE |
|---|---|---|
| Openness | 0.457 | 0.121 |
| Conscientiousness | 0.434 | 0.132 |
| Extraversion | 0.451 | 0.126 |
| Agreeableness | 0.315 | 0.117 |
| Neuroticism | 0.475 | 0.125 |
| **Average** | **0.426** | **0.124** |

## Important Principles
1. **This is a regression task.** Do NOT introduce classification metrics (accuracy, precision, recall, F1) or bin predictions into classes. CCC is the gold-standard metric.
2. **One model per trait.** Always train/predict 5 independent models; do not multi-output.
3. **Feature set is fixed at eGeMAPSv02 Functionals** (88 features). If adding features, document the new set and update the extraction pipeline.
4. **Use `Pool` objects** when passing data to CatBoost (efficient and avoids warnings).
5. **Cache extracted features** in `feature_cache/` as pickled dicts to avoid re-running OpenSMILE.
6. **Reproducibility:** Always set `random_seed=42` in CatBoost and `random_state=42` in sklearn.
7. **Plots go to `models/plots/`** — scatter (pred vs. actual), feature importance (top 20), residual distributions, trait distributions, correlation matrix, and CV results.
8. **Never commit raw audio data or large model files** (`.cbm`) to version control; add them to `.gitignore`.

## When Modifying This Project
- If adding a new script, follow the same logging style (`[INFO]`, `[OK]`, etc.) and argparse pattern.
- If changing hyperparameters, re-run 5-fold CV and update the baseline table above.
- If changing the feature set, regenerate `features.csv` via `extract_features.py` first.
- Always validate that column names between extraction and training match.
- Keep `create_ppt.py` in sync with the latest results and plots.

## References
- **TAFFC 2015 Preprint** — Computational Paralinguistics for personality recognition from speech (attached PDF)
- **CatBoost Unbiased Boosting Paper** — Prokhorenkova et al. on ordered boosting with target statistics (attached PDF)
- **eGeMAPSv02** — Eyben et al., "The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing," IEEE TAFFC, 2016.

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

---

## Conformal Prediction — Implementation Plan

> Based on: Angelopoulos & Bates (2022), *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* (arXiv:2107.07511v6).

### Goal
Add **distribution-free prediction intervals** to each of the 5 Big-5 trait predictions using **split conformal prediction**. Every prediction gets a rigorous interval guaranteed to contain the true trait value with probability ≥ 1 − α, **without any distributional assumptions**.

### Mapping to Our Project

| Paper concept | Our implementation |
|---|---|
| Pre-trained model f̂(x) | 5 × CatBoost regressors (already trained) |
| Calibration set (≥ 500 i.i.d.) | **Validation split** (2 000 samples) — never seen during training |
| Test set for evaluation | **Testing split** (2 000 samples) |
| Coverage level 1 − α | User-configurable, default **α = 0.10** (90% coverage) |

### New File: `conformal.py`
Central module for all conformal prediction logic. Structure:
- **Score functions:** `absolute_residual_score()`, `normalized_residual_score()`, `cqr_score()`
- **Calibration:** `calibrate_constant()`, `calibrate_adaptive()`, `calibrate_cqr()`
- **Prediction intervals:** `predict_constant_interval()`, `predict_adaptive_interval()`, `predict_cqr_interval()`
- **Uncertainty estimation:** `get_catboost_virtual_uncertainty()`, `train_residual_model()`
- **Evaluation:** `empirical_coverage()`, `mean_interval_width()`, `size_stratified_coverage()`, `coverage_correctness_check()`
- **Visualisation:** `plot_coverage_histogram()`, `plot_interval_widths()`, `plot_intervals_example()`, `plot_method_comparison()`

### Phase 1 — Constant-Width Conformal Intervals
- **Score:** s(x, y) = |y − f̂(x)| (absolute residual)
- **Quantile:** q̂ = ⌈(n+1)(1−α)⌉/n quantile of calibration scores
- **Interval:** C(x) = [f̂(x) − q̂, f̂(x) + q̂], clipped to [0, 1]
- **Artifacts:** `models/conformal_config.json` with `{trait: {q_hat, alpha, n_cal, method}}`
- **Plots:** `models/plots/conformal_coverage_histogram.png`

### Phase 2 — Adaptive Conformal Intervals (Section 2.3)
- **Score:** s(x, y) = |y − f̂(x)| / u(x), where u(x) is an uncertainty scalar
- **Interval:** C(x) = [f̂(x) − q̂·u(x), f̂(x) + q̂·u(x)], clipped to [0, 1]
- **Two options for u(x):**
  - **Option A:** CatBoost `virtual_ensembles_predict` (zero extra training)
  - **Option B:** Learned residual model — train CatBoost on (X, |y − f̂(x)|); save as `models/residual_<trait>.cbm`
- **Plots:** `models/plots/interval_width_distribution.png`

### Phase 3 — Conformalized Quantile Regression (Section 2.2)
- **Train 2 quantile models per trait:** `loss_function='Quantile:alpha=0.05'` and `'Quantile:alpha=0.95'`
- **Score:** s(x, y) = max(t̂_lo(x) − y, y − t̂_hi(x))
- **Interval:** C(x) = [t̂_lo(x) − q̂, t̂_hi(x) + q̂], clipped to [0, 1] (asymmetric, adaptive)
- **Models:** `models/catboost_<trait>_q05.cbm`, `models/catboost_<trait>_q95.cbm`
- **Plots:** `models/plots/cqr_intervals_example.png`

### Phase 4 — Evaluation & Diagnostics (Section 3)
- **Coverage correctness:** R = 1 000 random cal/val splits; histogram vs Beta(n+1−l, l) distribution
- **Size-stratified coverage (SSC):** Bin by interval width; report min-group coverage (should ≈ 1 − α)
- **Calibration set size sensitivity:** Coverage ± std as n varies 100 → 2 000
- **Per-trait summary:** For each trait × method: mean width, median width, coverage, SSC metric
- **Artifacts:** `models/conformal_evaluation.csv`
- **Plots:** `models/plots/coverage_histogram.png`, `ssc_metric.png`, `interval_vs_residual.png`, `calibration_size_sensitivity.png`

### Phase 5 — Production Integration
- Update `predict.py` with `--method` flag (`constant`, `adaptive`, `cqr`) and `--alpha` flag
- Update `create_ppt.py` with conformal prediction slides
- Add `scipy` to `requirements.txt` (for Beta distribution in diagnostics)

### Conformal Prediction Principles
1. **Validation set = calibration set.** It was never seen during training, satisfying the i.i.d. / exchangeability requirement.
2. **Testing set is for final evaluation only.** Never calibrate on it.
3. **Always clip intervals to [0, 1]** since trait targets are bounded.
4. **Report coverage alongside interval width** — narrow intervals are useless without valid coverage.
5. **Use `method='higher'`** in `np.quantile()` for the conformal quantile (matches the paper's ceiling function).
6. **q̂ values are per-trait and per-α.** Changing α requires recalibration.
7. **CQR is preferred** over constant-width when available, as it produces asymmetric intervals with near-conditional coverage.
8. **Never use conformal intervals as classification boundaries.** This remains a regression task.

### Success Criteria
- Empirical coverage on test set ≈ 90% (± 1.5%) for all 5 traits
- Average interval width < 0.35 (less than 35% of [0, 1] range)
- SSC metric ≥ 0.85 for adaptive/CQR methods
- CQR intervals ≥ 10% narrower on average than constant-width
- `random_seed=42` everywhere; fully reproducible

### Estimated Effort
| Phase | Effort | Priority |
|---|---|---|
| Phase 1 — Constant intervals | 2-3 h | 🔴 High |
| Phase 2 — Adaptive intervals | 3-4 h | 🟡 Medium |
| Phase 3 — CQR | 3-4 h | 🟡 Medium |
| Phase 4 — Evaluation | 2-3 h | 🟡 Medium |
| Phase 5 — Integration | 1-2 h | 🟢 Low |

---

## References
- **TAFFC 2015 Preprint** — Computational Paralinguistics for personality recognition from speech (attached PDF)
- **CatBoost Unbiased Boosting Paper** — Prokhorenkova et al. on ordered boosting with target statistics (attached PDF)
- **eGeMAPSv02** — Eyben et al., "The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing," IEEE TAFFC, 2016.
- **Conformal Prediction** — Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification," arXiv:2107.07511v6, 2022.
- **Conformalized Quantile Regression** — Romano, Patterson & Candès, NeurIPS 2019.

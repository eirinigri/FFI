# Implementation Plan: Conformal Prediction for FFI Personality Prediction

## Objective

Add **distribution-free prediction intervals** to each of the 5 Big-5 personality trait predictions using **split conformal prediction** (specifically, *Conformalized Scalar Uncertainty Estimates* — Section 2.3 of Angelopoulos & Bates, 2022). This gives every prediction a rigorous interval $[\hat{f}(x) - \hat{q}\,u(x),\;\hat{f}(x) + \hat{q}\,u(x)]$ guaranteed to contain the true trait value with probability ≥ 1 − α, **without any distributional assumptions**.

---

## Why This Approach Fits Our Project

| Paper technique | Our mapping |
|---|---|
| Pre-trained model $\hat{f}(x)$ | 5 × CatBoost regressors (already trained) |
| Heuristic uncertainty scalar $u(x)$ | CatBoost's `virtual_ensembles_predict` variance **or** a learned residual model $\hat{r}(x)$ |
| Calibration set (≥ 500 i.i.d. samples) | **Validation split** (2 000 samples) — well above the recommended n ≈ 1 000 |
| Score function $s(x,y)=\|y - \hat{f}(x)\| / u(x)$ | Same — multiplicative correction |
| Prediction set $C(x)=[\hat{f}(x) - \hat{q}\,u(x),\;\hat{f}(x) + \hat{q}\,u(x)]$ | Per-trait symmetric interval |
| Coverage level 1 − α | User-configurable, default **α = 0.10** (90% coverage) |

Our targets live in [0, 1], making intervals especially interpretable. With n = 2 000 calibration points, coverage will fluctuate by ≈ ±0.015 (see paper Table 1), which is excellent.

---

## Phased Implementation Plan

### Phase 1 — Baseline Conformal Intervals (constant width)
> Simplest approach: use **absolute residual** as the score, no uncertainty scalar.

**Score function:** $s(x, y) = |y - \hat{f}(x)|$

**What to build:**

| # | Task | File(s) | Details |
|---|---|---|---|
| 1.1 | Create `conformal.py` module | `conformal.py` | Core conformal prediction logic, reusable across scripts |
| 1.2 | `calibrate()` function | `conformal.py` | Compute conformal scores on calibration set, return $\hat{q}$ at level $\lceil(n+1)(1-\alpha)\rceil / n$ |
| 1.3 | `predict_interval()` function | `conformal.py` | Given $\hat{f}(x)$ and $\hat{q}$, return $[\hat{f}(x) - \hat{q},\;\hat{f}(x) + \hat{q}]$ clipped to [0, 1] |
| 1.4 | Coverage validation | `conformal.py` | Run R = 1 000 random recalibrations (shuffle cal + val), check histogram of coverage ≈ 1 − α |
| 1.5 | Integration into `train_catboost.py` | `train_catboost.py` | After final training, calibrate on validation set, save $\hat{q}$ per trait to `models/conformal_config.json` |
| 1.6 | Integration into `predict.py` | `predict.py` | Load $\hat{q}$, output intervals alongside point predictions |
| 1.7 | Interval width plot | `conformal.py` / `train_catboost.py` | Histogram of interval widths (constant in Phase 1, but establishes the plotting template) |

**Key code (Phase 1 core):**
```python
def calibrate_conformal(y_true, y_pred, alpha=0.10):
    """Compute the conformal quantile q̂ using absolute residual scores."""
    n = len(y_true)
    scores = np.abs(y_true - y_pred)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = np.quantile(scores, q_level, method='higher')
    return q_hat
```

**Deliverables:**
- `models/conformal_config.json` with `{trait: {q_hat, alpha, n_cal, method}}` for each trait
- Console output showing empirical coverage on a held-out test set
- `models/plots/conformal_coverage_histogram.png`

---

### Phase 2 — Adaptive Conformal Intervals (variable width via uncertainty scalar)
> Better intervals: narrow on easy samples, wide on hard ones (Section 2.3).

**Score function:** $s(x, y) = |y - \hat{f}(x)| \;/\; u(x)$

**Prediction set:** $C(x) = [\hat{f}(x) - \hat{q}\,u(x),\;\hat{f}(x) + \hat{q}\,u(x)]$

**Choosing $u(x)$ — two options to implement & compare:**

| Option | $u(x)$ definition | Pros | Cons |
|---|---|---|---|
| **A. Virtual ensembles** | `model.virtual_ensembles_predict(X, prediction_type='TotalUncertainty')` — CatBoost's built-in ensemble variance | Zero extra training; leverages CatBoost's ordered boosting | Requires CatBoost ≥ 1.0; uncertainty may be uncalibrated |
| **B. Learned residual model** | Train a second CatBoost to predict $|y - \hat{f}(x)|$ from the same features | Fully flexible; can capture heteroscedastic patterns | Needs an extra model per trait (10 models total) |

**What to build:**

| # | Task | File(s) | Details |
|---|---|---|---|
| 2.1 | Implement Option A: `get_uncertainty_virtual_ensembles()` | `conformal.py` | Use CatBoost virtual ensembles to get $u(x)$ per sample |
| 2.2 | Implement Option B: `train_residual_model()` | `conformal.py` | Train CatBoost on $(X, |y - \hat{f}(x)|)$; save as `models/residual_<trait>.cbm` |
| 2.3 | `calibrate_adaptive()` function | `conformal.py` | Compute $s_i = |y_i - \hat{f}(x_i)| / u(x_i)$, then $\hat{q}$ as before |
| 2.4 | `predict_adaptive_interval()` function | `conformal.py` | $[\hat{f}(x) - \hat{q}\,u(x),\;\hat{f}(x) + \hat{q}\,u(x)]$, clipped to [0, 1] |
| 2.5 | Compare Option A vs B | `train_catboost.py` | Report average interval width, coverage, and **adaptivity metrics** (see Phase 3) |
| 2.6 | Update `predict.py` | `predict.py` | Load residual model or use virtual ensembles; output adaptive intervals |

**Deliverables:**
- Adaptive intervals with variable width per sample
- Side-by-side comparison: constant vs adaptive interval widths
- `models/plots/interval_width_distribution.png` — histogram showing spread of adaptive widths

---

### Phase 3 — Conformalized Quantile Regression (CQR)
> Best-in-class for regression: directly estimate conditional quantiles (Section 2.2).

**Score function:** $s(x, y) = \max(\hat{t}_{\alpha/2}(x) - y,\; y - \hat{t}_{1-\alpha/2}(x))$

**Prediction set:** $C(x) = [\hat{t}_{\alpha/2}(x) - \hat{q},\;\hat{t}_{1-\alpha/2}(x) + \hat{q}]$

**What to build:**

| # | Task | File(s) | Details |
|---|---|---|---|
| 3.1 | Train quantile CatBoost models | `train_catboost.py` / `conformal.py` | For each trait, train 2 additional models with `loss_function='Quantile:alpha=0.05'` and `'Quantile:alpha=0.95'`. CatBoost natively supports quantile loss. |
| 3.2 | `calibrate_cqr()` function | `conformal.py` | $s_i = \max(\hat{t}_{lo}(x_i) - y_i,\; y_i - \hat{t}_{hi}(x_i))$; compute $\hat{q}$ |
| 3.3 | `predict_cqr_interval()` function | `conformal.py` | $[\hat{t}_{lo}(x) - \hat{q},\;\hat{t}_{hi}(x) + \hat{q}]$, clipped to [0, 1] |
| 3.4 | Save quantile models | `train_catboost.py` | `models/catboost_<trait>_q05.cbm`, `models/catboost_<trait>_q95.cbm` |
| 3.5 | Interval comparison across all 3 methods | `train_catboost.py` | Table + plot comparing constant, adaptive, and CQR |

**Deliverables:**
- 10 additional CatBoost models (2 quantile models × 5 traits)
- CQR-based intervals with asymmetric widths (narrower where data is tight)
- `models/plots/cqr_intervals_example.png` — visualisation of intervals on a sample of predictions

---

### Phase 4 — Evaluation & Diagnostics
> Rigorous evaluation per the paper's Section 3.

| # | Task | Details |
|---|---|---|
| 4.1 | **Coverage correctness check** (Section 3.3) | Run R = 1 000 random cal/val splits; histogram of empirical coverages; compare against Beta(n+1−l, l) theoretical distribution |
| 4.2 | **Size-stratified coverage (SSC)** (Section 3.1) | Bin predictions by interval width into 3-5 groups; report min-group coverage — should be close to 1 − α |
| 4.3 | **Feature-stratified coverage (FSC)** | Stratify by speaker gender or other metadata if available; report per-group coverage |
| 4.4 | **Interval width vs difficulty** | Scatter plot: interval width (y) vs absolute residual (x) — adaptive methods should show positive correlation |
| 4.5 | **Calibration set size sensitivity** | Plot coverage ± std as n varies from 100 to 2 000 (subsample calibration set) |
| 4.6 | **Per-trait summary table** | For each trait × method: mean width, median width, coverage, SSC metric |

**Deliverables:**
- `models/conformal_evaluation.csv` — full metrics table
- `models/plots/coverage_histogram.png`
- `models/plots/ssc_metric.png`
- `models/plots/interval_vs_residual.png`
- `models/plots/calibration_size_sensitivity.png`

---

### Phase 5 — Production Integration & Presentation

| # | Task | File(s) | Details |
|---|---|---|---|
| 5.1 | Update `predict.py` | `predict.py` | Add `--method` flag (`constant`, `adaptive`, `cqr`); add `--alpha` flag; display intervals with bar chart |
| 5.2 | Update `create_ppt.py` | `create_ppt.py` | Add slide(s) on conformal prediction: methodology, interval examples, coverage results |
| 5.3 | Save conformal artifacts | `models/` | `conformal_config.json` (all $\hat{q}$ values, method metadata), quantile models, residual models |
| 5.4 | Update `.github/copilot-instructions.md` | `.github/copilot-instructions.md` | Document conformal prediction additions: new files, new models, new metrics |
| 5.5 | Update `requirements.txt` | `requirements.txt` | Add `scipy` (for Beta distribution in diagnostics) if not already present |

---

## New File: `conformal.py` — Module Outline

```
conformal.py
├── CONSTANTS
│   └── DEFAULT_ALPHA = 0.10
│
├── Score Functions
│   ├── absolute_residual_score(y_true, y_pred)
│   ├── normalized_residual_score(y_true, y_pred, uncertainty)
│   └── cqr_score(y_true, q_lo, q_hi)
│
├── Calibration
│   ├── compute_quantile(scores, alpha, n)
│   ├── calibrate_constant(y_true, y_pred, alpha)
│   ├── calibrate_adaptive(y_true, y_pred, uncertainty, alpha)
│   └── calibrate_cqr(y_true, q_lo, q_hi, alpha)
│
├── Prediction Intervals
│   ├── predict_constant_interval(y_pred, q_hat)
│   ├── predict_adaptive_interval(y_pred, q_hat, uncertainty)
│   └── predict_cqr_interval(q_lo, q_hi, q_hat)
│
├── Uncertainty Estimation
│   ├── get_catboost_virtual_uncertainty(model, X)
│   └── train_residual_model(X_train, residuals_train, trait_name, model_dir)
│
├── Evaluation
│   ├── empirical_coverage(y_true, lower, upper)
│   ├── mean_interval_width(lower, upper)
│   ├── size_stratified_coverage(y_true, lower, upper, n_bins=5)
│   ├── coverage_correctness_check(scores, alpha, n_cal, n_val, R=1000)
│   └── calibration_size_sensitivity(scores, alpha, sizes, R=100)
│
└── Visualization
    ├── plot_coverage_histogram(coverages, alpha, output_dir)
    ├── plot_interval_widths(widths_dict, output_dir)
    ├── plot_intervals_example(y_true, y_pred, lower, upper, trait, output_dir)
    ├── plot_ssc_metric(ssc_results, output_dir)
    └── plot_method_comparison(results_dict, output_dir)
```

---

## Data Flow

```
                    ┌──────────────┐
                    │  training/   │  6 000 samples
                    │  (60%)       │──────────► Train CatBoost models (point + quantile)
                    └──────────────┘
                                          │
                    ┌──────────────┐       ▼
                    │  validation/ │  2 000 samples
                    │  (20%)       │──────────► CALIBRATION SET for conformal prediction
                    └──────────────┘       │
                                           ├─ Compute conformal scores s_i
                                           ├─ Compute q̂ at level ⌈(n+1)(1−α)⌉/n
                                           └─ Save q̂ to conformal_config.json
                    ┌──────────────┐
                    │  testing/    │  2 000 samples
                    │  (20%)       │──────────► EVALUATION: verify coverage ≈ 1 − α
                    └──────────────┘
```

> **Important:** The validation set is used as the **calibration set** for conformal prediction. It was **never** seen during model training, satisfying the i.i.d. / exchangeability requirement. The testing set is held out for final evaluation.

---

## Implementation Order & Estimated Effort

| Phase | Description | Estimated Effort | Priority |
|---|---|---|---|
| **Phase 1** | Baseline constant-width conformal intervals | **2-3 hours** | 🔴 High — delivers the core guarantee |
| **Phase 2** | Adaptive intervals (uncertainty scalar) | **3-4 hours** | 🟡 Medium — improves interval quality |
| **Phase 3** | Conformalized Quantile Regression | **3-4 hours** | 🟡 Medium — best interval quality |
| **Phase 4** | Full evaluation & diagnostics | **2-3 hours** | 🟡 Medium — validates correctness |
| **Phase 5** | Production integration & docs | **1-2 hours** | 🟢 Low — polish & presentation |

**Total estimated effort: ~12-16 hours**

---

## Success Criteria

1. ✅ **Coverage guarantee holds:** Empirical coverage on test set ≈ 90% (± 1.5%) for all 5 traits
2. ✅ **Intervals are informative:** Average interval width < 0.35 (i.e., less than 35% of the [0,1] range)
3. ✅ **Adaptivity:** SSC metric ≥ 0.85 for adaptive/CQR methods (conditional coverage close to marginal)
4. ✅ **CQR outperforms constant:** CQR intervals are ≥ 10% narrower on average than constant-width
5. ✅ **Reproducibility:** `random_seed=42` everywhere; results reproducible from scratch
6. ✅ **No classification metrics:** All evaluation uses CCC, RMSE, coverage, interval width — never accuracy/F1

---

## References

- Angelopoulos, A. N. & Bates, S. (2022). *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* arXiv:2107.07511v6
- Romano, Y., Patterson, E., & Candès, E. (2019). *Conformalized Quantile Regression.* NeurIPS.
- CatBoost docs: Virtual Ensembles for uncertainty estimation
- CatBoost docs: Quantile loss function (`Quantile:alpha=τ`)

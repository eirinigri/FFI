"""
Robustness checks for reviewer-facing methodology questions.

This script provides two targeted analyses:
1. Conformal rerun with a calibration split never used for early stopping.
2. Paired bootstrap uncertainty for the CatBoost vs XGBoost model comparison.
3. Bootstrap CCC intervals and paired deltas for the main thesis comparisons.
4. Error-by-label-band summaries showing where the CatBoost models fail.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kaf10-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.uncertainty.conformal import (
    TRAITS,
    calibrate_constant,
    calibrate_adaptive,
    empirical_coverage,
    get_catboost_virtual_uncertainty,
    mean_interval_width,
    predict_adaptive_interval,
    predict_constant_interval,
    size_stratified_coverage,
)
from train_tabular_model_baselines import (
    TRAIT_LABELS,
    concordance_correlation_coefficient,
    load_dataset,
)
from src.plotting.paper import save_figure, setup_paper_style

setup_paper_style()


def train_catboost_predictions(X_train, Y_train, X_val, Y_val, X_test):
    """Train one CatBoost model per trait and return predictions plus models."""
    preds_val = np.zeros((len(X_val), len(TRAITS)))
    preds_test = np.zeros((len(X_test), len(TRAITS)))
    models = {}

    for idx, trait in enumerate(TRAITS):
        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            early_stopping_rounds=50,
            verbose=0,
            random_seed=42,
        )
        model.fit(
            Pool(X_train, Y_train[:, idx]),
            eval_set=Pool(X_val, Y_val[:, idx]),
            use_best_model=True,
        )
        preds_val[:, idx] = model.predict(X_val)
        preds_test[:, idx] = model.predict(X_test)
        models[trait] = model

    return models, preds_val, preds_test


def train_xgboost_predictions(X_train, Y_train, X_val, Y_val, X_test):
    """Train one XGBoost model per trait and return predictions."""
    preds_test = np.zeros((len(X_test), len(TRAITS)))

    for idx, _trait in enumerate(TRAITS):
        model = XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=6,
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=50,
            random_state=42,
            tree_method="hist",
            n_jobs=1,
        )
        model.fit(
            X_train,
            Y_train[:, idx],
            eval_set=[(X_val, Y_val[:, idx])],
            verbose=False,
        )
        preds_test[:, idx] = model.predict(X_test)

    return preds_test


def train_ridge_predictions(X_train, Y_train, X_test):
    """Train one regularized linear regressor per trait and return predictions."""
    preds_test = np.zeros((len(X_test), len(TRAITS)))

    for idx, _trait in enumerate(TRAITS):
        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=1.0),
        )
        model.fit(X_train, Y_train[:, idx])
        preds_test[:, idx] = model.predict(X_test)

    return preds_test


def macro_ccc(y_true, y_pred):
    """Average CCC across the five traits."""
    scores = [
        concordance_correlation_coefficient(y_true[:, idx], y_pred[:, idx])
        for idx in range(len(TRAITS))
    ]
    return float(np.mean(scores))


def paired_bootstrap_macro_ccc(y_true, pred_a, pred_b, n_boot=1000, seed=42):
    """Return paired bootstrap CI for macro CCC delta (A - B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    deltas = np.zeros(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[b] = macro_ccc(y_true[idx], pred_a[idx]) - macro_ccc(y_true[idx], pred_b[idx])

    return {
        "n_bootstrap": int(n_boot),
        "point_delta": float(macro_ccc(y_true, pred_a) - macro_ccc(y_true, pred_b)),
        "mean_delta": float(np.mean(deltas)),
        "ci_lower_95": float(np.quantile(deltas, 0.025)),
        "ci_upper_95": float(np.quantile(deltas, 0.975)),
        "prob_delta_gt_zero": float(np.mean(deltas > 0)),
    }


def bootstrap_ccc_ci(y_true, y_pred, n_boot=1000, seed=42):
    """Bootstrap a 95% CI for CCC on a single target."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = np.zeros(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[b] = concordance_correlation_coefficient(y_true[idx], y_pred[idx])

    point = concordance_correlation_coefficient(y_true, y_pred)
    return {
        "point_estimate": float(point),
        "ci_lower_95": float(np.quantile(samples, 0.025)),
        "ci_upper_95": float(np.quantile(samples, 0.975)),
    }


def bootstrap_macro_ccc_ci(y_true, y_pred, n_boot=1000, seed=42):
    """Bootstrap a 95% CI for macro-average CCC across traits."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = np.zeros(n_boot, dtype=float)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[b] = macro_ccc(y_true[idx], y_pred[idx])

    point = macro_ccc(y_true, y_pred)
    return {
        "point_estimate": float(point),
        "ci_lower_95": float(np.quantile(samples, 0.025)),
        "ci_upper_95": float(np.quantile(samples, 0.975)),
    }


def paired_bootstrap_trait_ccc(y_true, pred_a, pred_b, n_boot=1000, seed=42):
    """Return paired bootstrap deltas for each trait CCC (A - B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rows = []

    for idx, trait in enumerate(TRAITS):
        deltas = np.zeros(n_boot, dtype=float)
        for b in range(n_boot):
            sample_idx = rng.integers(0, n, size=n)
            deltas[b] = (
                concordance_correlation_coefficient(y_true[sample_idx, idx], pred_a[sample_idx, idx])
                - concordance_correlation_coefficient(y_true[sample_idx, idx], pred_b[sample_idx, idx])
            )

        point_delta = (
            concordance_correlation_coefficient(y_true[:, idx], pred_a[:, idx])
            - concordance_correlation_coefficient(y_true[:, idx], pred_b[:, idx])
        )
        rows.append(
            {
                "level": "trait_delta",
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "model": "",
                "comparison": "",
                "metric": "ccc_delta",
                "point_estimate": float(point_delta),
                "ci_lower_95": float(np.quantile(deltas, 0.025)),
                "ci_upper_95": float(np.quantile(deltas, 0.975)),
                "prob_gt_zero": float(np.mean(deltas > 0)),
            }
        )
    return rows


def load_saved_catboost_predictions(feature_cols, X_test, model_dir):
    """Load the saved thesis CatBoost models and predict on the test split."""
    preds_test = np.zeros((len(X_test), len(TRAITS)))
    for idx, trait in enumerate(TRAITS):
        model = CatBoostRegressor()
        model.load_model(os.path.join(model_dir, f"catboost_{trait}.cbm"))
        preds_test[:, idx] = model.predict(X_test)
    return preds_test


def plot_disjoint_conformal_summary(result_df, output_path):
    """Create a thesis-ready summary plot for the disjoint conformal protocol."""
    traits = [TRAIT_LABELS[trait] for trait in TRAITS]
    const = result_df[result_df["method"] == "constant_disjoint"].set_index("trait")
    adap = result_df[result_df["method"] == "adaptive_disjoint"].set_index("trait")

    x = np.arange(len(TRAITS))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    axes[0].bar(x - width / 2, const.loc[TRAITS, "coverage"], width, label="Constant", color="#4C72B0", edgecolor="black")
    axes[0].bar(x + width / 2, adap.loc[TRAITS, "coverage"], width, label="Adaptive", color="#DD8452", edgecolor="black")
    axes[0].axhline(0.90, color="black", linestyle="--", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(traits, rotation=15)
    axes[0].set_ylabel("Coverage")
    axes[0].set_title("(a) Coverage")
    axes[0].set_ylim(0.84, 0.94)
    axes[0].legend()

    axes[1].bar(x - width / 2, const.loc[TRAITS, "mean_width"], width, label="Constant", color="#4C72B0", edgecolor="black")
    axes[1].bar(x + width / 2, adap.loc[TRAITS, "mean_width"], width, label="Adaptive", color="#DD8452", edgecolor="black")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(traits, rotation=15)
    axes[1].set_ylabel("Mean interval width")
    axes[1].set_title("(b) Mean interval width")

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def run_disjoint_conformal_check(df, feature_cols, target_cols, output_dir):
    """Rerun conformal with a dedicated calibration half untouched by early stopping."""
    rng = np.random.default_rng(42)
    has_new_splits = 'train' in df['split'].values
    if has_new_splits:
        df_train = df[df["split"] == "train"].reset_index(drop=True)
        df_val_early = df[df["split"] == "validation"].reset_index(drop=True)
        df_val_cal = df[df["split"] == "cp-calibration"].reset_index(drop=True)
        df_test = df[df["split"] == "test"].reset_index(drop=True)
    else:
        df_train = df[df["split"] == "training"].reset_index(drop=True)
        df_val = df[df["split"] == "validation"].reset_index(drop=True)
        df_test = df[df["split"] == "testing"].reset_index(drop=True)

        perm = rng.permutation(len(df_val))
        early_idx = perm[: len(df_val) // 2]
        cal_idx = perm[len(df_val) // 2 :]
        df_val_early = df_val.iloc[np.sort(early_idx)].reset_index(drop=True)
        df_val_cal = df_val.iloc[np.sort(cal_idx)].reset_index(drop=True)

    X_train = df_train[feature_cols].values
    Y_train = df_train[target_cols].values
    X_val_early = df_val_early[feature_cols].values
    Y_val_early = df_val_early[target_cols].values
    X_val_cal = df_val_cal[feature_cols].values
    Y_val_cal = df_val_cal[target_cols].values
    X_test = df_test[feature_cols].values
    Y_test = df_test[target_cols].values

    models, pred_cal, pred_test = train_catboost_predictions(
        X_train, Y_train, X_val_early, Y_val_early, X_test
    )

    # Need calibration predictions from the trained models on the untouched calibration half.
    pred_cal = np.column_stack(
        [models[trait].predict(X_val_cal) for trait in TRAITS]
    )
    unc_cal = np.column_stack(
        [get_catboost_virtual_uncertainty(models[trait], X_val_cal) for trait in TRAITS]
    )
    unc_test = np.column_stack(
        [get_catboost_virtual_uncertainty(models[trait], X_test) for trait in TRAITS]
    )

    rows = []
    for idx, trait in enumerate(TRAITS):
        constant = calibrate_constant(Y_val_cal[:, idx], pred_cal[:, idx], alpha=0.10)
        low_c, up_c = predict_constant_interval(pred_test[:, idx], constant["q_hat"])

        adaptive = calibrate_adaptive(
            Y_val_cal[:, idx], pred_cal[:, idx], unc_cal[:, idx], alpha=0.10
        )
        low_a, up_a = predict_adaptive_interval(
            pred_test[:, idx], adaptive["q_hat"], unc_test[:, idx]
        )

        rows.append(
            {
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "method": "constant_disjoint",
                "alpha": 0.10,
                "n_early_stop": int(len(df_val_early)),
                "n_calibration": int(len(df_val_cal)),
                "q_hat": float(constant["q_hat"]),
                "coverage": empirical_coverage(Y_test[:, idx], low_c, up_c),
                "mean_width": mean_interval_width(low_c, up_c),
                "median_width": float(np.median(up_c - low_c)),
                "ssc": size_stratified_coverage(Y_test[:, idx], low_c, up_c),
            }
        )
        rows.append(
            {
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "method": "adaptive_disjoint",
                "alpha": 0.10,
                "n_early_stop": int(len(df_val_early)),
                "n_calibration": int(len(df_val_cal)),
                "q_hat": float(adaptive["q_hat"]),
                "coverage": empirical_coverage(Y_test[:, idx], low_a, up_a),
                "mean_width": mean_interval_width(low_a, up_a),
                "median_width": float(np.median(up_a - low_a)),
                "ssc": size_stratified_coverage(Y_test[:, idx], low_a, up_a),
            }
        )

    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(output_dir, "disjoint_conformal_evaluation.csv")
    out_df.to_csv(out_csv, index=False)
    plot_disjoint_conformal_summary(
        out_df, os.path.join(output_dir, "disjoint_conformal_summary.png")
    )
    return out_csv


def run_bootstrap_check(df, feature_cols, target_cols, output_dir):
    """Train CatBoost/XGBoost on the official split and compute paired bootstrap CI."""
    has_new_splits = 'train' in df['split'].values
    if has_new_splits:
        df_train = df[df["split"] == "train"].reset_index(drop=True)
        df_val = df[df["split"] == "validation"].reset_index(drop=True)
        df_test = df[df["split"] == "test"].reset_index(drop=True)
    else:
        df_train = df[df["split"] == "training"].reset_index(drop=True)
        df_val = df[df["split"] == "validation"].reset_index(drop=True)
        df_test = df[df["split"] == "testing"].reset_index(drop=True)

    X_train = df_train[feature_cols].values
    Y_train = df_train[target_cols].values
    X_val = df_val[feature_cols].values
    Y_val = df_val[target_cols].values
    X_test = df_test[feature_cols].values
    Y_test = df_test[target_cols].values

    print("[INFO] Bootstrap check: training CatBoost...")
    _, _, cat_test = train_catboost_predictions(X_train, Y_train, X_val, Y_val, X_test)
    print("[INFO] Bootstrap check: training XGBoost...")
    xgb_test = train_xgboost_predictions(X_train, Y_train, X_val, Y_val, X_test)

    print("[INFO] Bootstrap check: resampling macro CCC delta...")
    summary = paired_bootstrap_macro_ccc(Y_test, cat_test, xgb_test)
    out_json = os.path.join(output_dir, "catboost_vs_xgboost_bootstrap.json")
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return out_json


def run_model_ci_summary(df, feature_cols, target_cols, model_dir, output_dir):
    """Export bootstrap CCC intervals and paired model deltas for thesis reporting."""
    has_new_splits = 'train' in df['split'].values
    if has_new_splits:
        df_train = df[df["split"] == "train"].reset_index(drop=True)
        df_val = df[df["split"] == "validation"].reset_index(drop=True)
        df_test = df[df["split"] == "test"].reset_index(drop=True)
    else:
        df_train = df[df["split"] == "training"].reset_index(drop=True)
        df_val = df[df["split"] == "validation"].reset_index(drop=True)
        df_test = df[df["split"] == "testing"].reset_index(drop=True)

    X_train = df_train[feature_cols].values
    Y_train = df_train[target_cols].values
    X_val = df_val[feature_cols].values
    Y_val = df_val[target_cols].values
    X_test = df_test[feature_cols].values
    Y_test = df_test[target_cols].values

    cat_test = load_saved_catboost_predictions(feature_cols, X_test, model_dir)
    xgb_test = train_xgboost_predictions(X_train, Y_train, X_val, Y_val, X_test)
    ridge_test = train_ridge_predictions(X_train, Y_train, X_test)

    rows = []
    for idx, trait in enumerate(TRAITS):
        ci = bootstrap_ccc_ci(Y_test[:, idx], cat_test[:, idx])
        rows.append(
            {
                "level": "trait_ci",
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "model": "CatBoost",
                "comparison": "",
                "metric": "ccc",
                **ci,
                "prob_gt_zero": "",
            }
        )

    for model_name, preds in [
        ("CatBoost", cat_test),
        ("Ridge", ridge_test),
        ("XGBoost", xgb_test),
    ]:
        ci = bootstrap_macro_ccc_ci(Y_test, preds)
        rows.append(
            {
                "level": "macro_ci",
                "trait": "macro_average",
                "trait_label": "Macro Average",
                "model": model_name,
                "comparison": "",
                "metric": "ccc",
                **ci,
                "prob_gt_zero": "",
            }
        )

    for name, preds in [("CatBoost - Ridge", ridge_test), ("CatBoost - XGBoost", xgb_test)]:
        delta = paired_bootstrap_macro_ccc(Y_test, cat_test, preds)
        rows.append(
            {
                "level": "macro_delta",
                "trait": "macro_average",
                "trait_label": "Macro Average",
                "model": "",
                "comparison": name,
                "metric": "ccc_delta",
                "point_estimate": delta["point_delta"],
                "ci_lower_95": delta["ci_lower_95"],
                "ci_upper_95": delta["ci_upper_95"],
                "prob_gt_zero": delta["prob_delta_gt_zero"],
            }
        )

    rows.extend(paired_bootstrap_trait_ccc(Y_test, cat_test, ridge_test, seed=42))
    for row in rows[-len(TRAITS):]:
        row["comparison"] = "CatBoost - Ridge"
    rows.extend(paired_bootstrap_trait_ccc(Y_test, cat_test, xgb_test, seed=42))
    for row in rows[-len(TRAITS):]:
        row["comparison"] = "CatBoost - XGBoost"

    out_csv = os.path.join(output_dir, "model_ci_summary.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv


def run_error_by_label_band(df, feature_cols, target_cols, model_dir, output_dir):
    """Summarise where the saved CatBoost models fail across label ranges."""
    has_new_splits = 'train' in df['split'].values
    test_split_name = 'test' if has_new_splits else 'testing'
    df_test = df[df["split"] == test_split_name].reset_index(drop=True)
    X_test = df_test[feature_cols].values
    preds = load_saved_catboost_predictions(feature_cols, X_test, model_dir)

    rows = []
    for idx, trait in enumerate(TRAITS):
        y_true = df_test[target_cols[idx]].values
        y_pred = preds[:, idx]
        residual = np.abs(y_true - y_pred)
        bias = y_pred - y_true
        bands = pd.cut(
            y_true,
            bins=[-1.0, 0.33, 0.67, 2.0],
            labels=["low", "mid", "high"],
        )

        for band in ["low", "mid", "high"]:
            mask = bands.astype(str) == band
            rows.append(
                {
                    "trait": trait,
                    "trait_label": TRAIT_LABELS[trait],
                    "label_band": band,
                    "n": int(mask.sum()),
                    "mae": float(residual[mask].mean()) if mask.sum() else np.nan,
                    "signed_bias": float(bias[mask].mean()) if mask.sum() else np.nan,
                }
            )

        rows.append(
            {
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "label_band": "all",
                "n": int(len(y_true)),
                "mae": float(residual.mean()),
                "signed_bias": float(bias.mean()),
            }
        )

    out_csv = os.path.join(output_dir, "error_by_label_band.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return out_csv


def main():
    parser = argparse.ArgumentParser(description="Run reviewer-facing robustness checks")
    parser.add_argument("--features", default="data/processed/features.csv")
    parser.add_argument("--output_dir", default="results/robustness")
    parser.add_argument("--model_dir", default="models/final_catboost")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    df, feature_cols, target_cols = load_dataset(args.features)

    conformal_csv = run_disjoint_conformal_check(df, feature_cols, target_cols, args.output_dir)
    bootstrap_json = run_bootstrap_check(df, feature_cols, target_cols, args.output_dir)
    model_ci_csv = run_model_ci_summary(
        df, feature_cols, target_cols, args.model_dir, args.output_dir
    )
    error_csv = run_error_by_label_band(
        df, feature_cols, target_cols, args.model_dir, args.output_dir
    )

    print("[OK] Wrote:", conformal_csv)
    print("[OK] Wrote:", bootstrap_json)
    print("[OK] Wrote:", model_ci_csv)
    print("[OK] Wrote:", error_csv)


if __name__ == "__main__":
    main()

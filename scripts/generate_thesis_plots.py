"""
Generate additional thesis-friendly plots from existing training artifacts.

This script does not retrain models. It reads saved CSVs and CatBoost models to
produce a few compact summary figures that are easier to use in a thesis than
raw per-trait artifact dumps.
"""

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
import seaborn as sns
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting.paper import (
    TRAIT_ABBREVIATIONS,
    save_figure,
    setup_paper_style,
    simplify_feature_name,
)
from src.uncertainty.conformal import (
    calibration_size_sensitivity,
    coverage_correctness_check,
    get_catboost_virtual_uncertainty,
    plot_calibration_size_sensitivity,
    plot_coverage_histogram,
    predict_adaptive_interval,
    predict_constant_interval,
)

TRAITS = [
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
]

TRAIT_LABELS = {
    "openness": "Openness",
    "conscientiousness": "Conscientiousness",
    "extraversion": "Extraversion",
    "agreeableness": "Agreeableness",
    "neuroticism": "Neuroticism",
}


def reflect_neuroticism(values):
    """Convert FIv2's Emotional Stability direction to Neuroticism for plots."""
    return 1.0 - np.asarray(values)


def use_neuroticism_scale(df):
    """Return a copy with the fifth target shown as canonical Neuroticism."""
    df = df.copy()
    df["target_neuroticism"] = reflect_neuroticism(df["target_neuroticism"])
    return df


def concordance_correlation_coefficient(y_true, y_pred):
    """Compute Lin's concordance correlation coefficient."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    rho = covariance / (std_true * std_pred + 1e-8)
    return float((2 * rho * std_true * std_pred) / (var_true + var_pred + (mean_true - mean_pred) ** 2 + 1e-8))


def load_test_predictions(features_path, model_dir):
    """Load saved CatBoost models and return test labels/predictions."""
    df = pd.read_csv(features_path)
    feature_cols = [
        column
        for column in df.columns
        if not column.startswith("target_") and column not in ["file", "split"]
    ]
    has_new_splits = 'train' in df['split'].values
    test_split = 'test' if has_new_splits else 'testing'
    test_df = df[df["split"] == test_split].reset_index(drop=True)
    X_test = test_df[feature_cols].values

    y_true = {}
    y_pred = {}
    for trait in TRAITS:
        model = CatBoostRegressor()
        model.load_model(os.path.join(model_dir, f"catboost_{trait}.cbm"))
        y_true[trait] = test_df[f"target_{trait}"].values
        y_pred[trait] = model.predict(X_test)
        if trait == "neuroticism":
            y_true[trait] = reflect_neuroticism(y_true[trait])
            y_pred[trait] = reflect_neuroticism(y_pred[trait])
    return y_true, y_pred


def load_predictions_for_split(features_path, model_dir, split):
    """Load labels, predictions, and model objects for one dataset split."""
    df = pd.read_csv(features_path)
    feature_cols = [
        column
        for column in df.columns
        if not column.startswith("target_") and column not in ["file", "split"]
    ]
    has_new_splits = 'train' in df['split'].values
    mapped_split = split
    if has_new_splits:
        if split == 'testing':
            mapped_split = 'test'
        elif split == 'training':
            mapped_split = 'train'
    else:
        if split == 'test':
            mapped_split = 'testing'
        elif split == 'train':
            mapped_split = 'training'
    split_df = df[df["split"] == mapped_split].reset_index(drop=True)
    X = split_df[feature_cols].values

    y_true = {}
    y_pred = {}
    models = {}
    for trait in TRAITS:
        model = CatBoostRegressor()
        model.load_model(os.path.join(model_dir, f"catboost_{trait}.cbm"))
        models[trait] = model
        y_true[trait] = split_df[f"target_{trait}"].values
        y_pred[trait] = model.predict(X)
        if trait == "neuroticism":
            y_true[trait] = reflect_neuroticism(y_true[trait])
            y_pred[trait] = reflect_neuroticism(y_pred[trait])
    return X, y_true, y_pred, models


def plot_scatter_all_traits(features_path, model_dir, output_dir):
    """Compact density scatter plot for the paper."""
    y_true, y_pred = load_test_predictions(features_path, model_dir)
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.6), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, trait in enumerate(TRAITS):
        ax = axes[idx]
        ccc = concordance_correlation_coefficient(y_true[trait], y_pred[trait])
        ax.hexbin(
            y_true[trait],
            y_pred[trait],
            gridsize=28,
            extent=(0, 1, 0, 1),
            mincnt=1,
            cmap="Blues",
            linewidths=0,
        )
        ax.plot([0, 1], [0, 1], color="#C44E52", linestyle="--", linewidth=0.9)
        ax.set_title(f"({chr(97 + idx)}) {TRAIT_LABELS[trait]}\nCCC = {ccc:.3f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")

    axes[0].set_ylabel("Predicted")
    axes[3].set_ylabel("Predicted")
    axes[3].set_xlabel("Actual")
    axes[4].set_xlabel("Actual")
    axes[5].axis("off")
    axes[5].plot([], [], color="#C44E52", linestyle="--", linewidth=0.9, label="Perfect prediction")
    axes[5].legend(loc="center", frameon=False)
    fig.tight_layout(w_pad=0.6, h_pad=0.7)

    path = os.path.join(output_dir, "scatter_all_traits.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_trait_difficulty(training_df, output_dir):
    """Plot CatBoost performance per trait using CCC and R^2."""
    df = training_df.copy()
    df["trait_label"] = df["trait"].map(TRAIT_LABELS)
    df = df.sort_values("ccc", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))

    df["trait_abbrev"] = df["trait"].map(TRAIT_ABBREVIATIONS)
    axes[0].bar(df["trait_abbrev"], df["ccc"], color="#4C72B0", edgecolor="black")
    axes[0].set_title("(a) CCC")
    axes[0].set_ylabel("CCC")
    axes[0].set_ylim(0, max(0.55, df["ccc"].max() + 0.05))

    axes[1].bar(df["trait_abbrev"], df["r2"], color="#55A868", edgecolor="black")
    axes[1].set_title(r"(b) $R^2$")
    axes[1].set_ylabel("$R^2$")
    axes[1].set_ylim(0, max(0.4, df["r2"].max() + 0.05))

    fig.tight_layout()
    path = os.path.join(output_dir, "trait_difficulty_summary.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_gain_over_baselines(comparison_df, output_dir):
    """Plot CatBoost gains over Ridge and DummyMean as a heatmap."""
    df_filtered = comparison_df[comparison_df["trait"] != "macro_average"]
    pivot = df_filtered.pivot(index="trait", columns="model", values="ccc")
    gains = pd.DataFrame({
        "vs DummyMean": pivot["CatBoost"] - pivot["DummyMean"],
        "vs Ridge": pivot["CatBoost"] - pivot["Ridge"],
    })
    gains.index = [TRAIT_LABELS[trait] for trait in gains.index]

    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    sns.heatmap(
        gains,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "CCC gain"},
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    path = os.path.join(output_dir, "catboost_gain_over_baselines.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_conformal_summary(conformal_df, output_dir):
    """Compare conformal calibration methods on coverage and width."""
    df = conformal_df.copy()
    df["trait_label"] = df["trait"].map(TRAIT_LABELS)

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    x = np.arange(len(TRAITS))
    width = 0.36

    const = df[df["method"] == "constant"].set_index("trait").loc[TRAITS]
    adap = df[df["method"] == "adaptive"].set_index("trait").loc[TRAITS]

    axes[0].bar(x - width / 2, const["coverage"], width, label="Constant", color="#4C72B0")
    axes[0].bar(x + width / 2, adap["coverage"], width, label="Adaptive", color="#C44E52")
    axes[0].axhline(0.90, linestyle="--", color="black", linewidth=1.2, label="Target 90%")
    axes[0].set_title("(a) Coverage")
    axes[0].set_ylabel("Coverage")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([TRAIT_ABBREVIATIONS[t] for t in TRAITS])
    axes[0].set_ylim(0.84, 0.94)
    axes[0].legend(frameon=False)

    axes[1].bar(x - width / 2, const["mean_width"], width, label="Constant", color="#4C72B0")
    axes[1].bar(x + width / 2, adap["mean_width"], width, label="Adaptive", color="#C44E52")
    axes[1].set_title("(b) Mean interval width")
    axes[1].set_ylabel("Mean interval width")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([TRAIT_ABBREVIATIONS[t] for t in TRAITS])
    axes[1].legend(frameon=False)

    fig.tight_layout()
    path = os.path.join(output_dir, "conformal_summary_comparison.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_disjoint_conformal_summary(result_df, output_dir):
    """Primary disjoint conformal plot with a zoomed coverage axis."""
    const = result_df[result_df["method"] == "constant_disjoint"].set_index("trait").loc[TRAITS]
    adap = result_df[result_df["method"] == "adaptive_disjoint"].set_index("trait").loc[TRAITS]

    labels = [TRAIT_ABBREVIATIONS[trait] for trait in TRAITS]
    x = np.arange(len(TRAITS))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))

    axes[0].bar(x - width / 2, const["coverage"], width, label="Constant", color="#4C72B0", edgecolor="black")
    axes[0].bar(x + width / 2, adap["coverage"], width, label="Adaptive", color="#DD8452", edgecolor="black")
    axes[0].axhline(0.90, color="black", linestyle="--", linewidth=0.9, label="Target")
    axes[0].set_ylim(0.84, 0.94)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Coverage")
    axes[0].set_title("(a) Coverage")
    axes[0].legend(frameon=False, loc="upper left")

    axes[1].bar(x - width / 2, const["mean_width"], width, label="Constant", color="#4C72B0", edgecolor="black")
    axes[1].bar(x + width / 2, adap["mean_width"], width, label="Adaptive", color="#DD8452", edgecolor="black")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Mean interval width")
    axes[1].set_title("(b) Width")

    fig.tight_layout()
    path = os.path.join(output_dir, "disjoint_conformal_summary.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_feature_importance_heatmap(features_path, model_dir, output_dir, top_n=12):
    """Show the most important features across all traits in one heatmap."""
    df = pd.read_csv(features_path, nrows=5)
    feature_cols = [
        column
        for column in df.columns
        if not column.startswith("target_") and column not in ["file", "split"]
    ]

    importance_map = {}
    for trait in TRAITS:
        model = CatBoostRegressor()
        model.load_model(os.path.join(model_dir, f"catboost_{trait}.cbm"))
        importance_map[trait] = model.get_feature_importance()

    importance_df = pd.DataFrame(importance_map, index=feature_cols)
    top_features = importance_df.mean(axis=1).sort_values(ascending=False).head(top_n).index
    heatmap_df = importance_df.loc[top_features, TRAITS]
    heatmap_df.index = [simplify_feature_name(feature) for feature in heatmap_df.index]
    heatmap_df.columns = [TRAIT_ABBREVIATIONS[trait] for trait in TRAITS]

    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".2f",
        cmap="mako",
        linewidths=0.4,
        ax=ax,
        cbar_kws={"label": "Feature importance"},
    )
    ax.set_xlabel("Trait")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    path = os.path.join(output_dir, "feature_importance_heatmap.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_learning_curves_from_history(history_path, output_dir):
    """Render CatBoost learning curves from the saved history CSV."""
    history_df = pd.read_csv(history_path)
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.6))
    axes = axes.flatten()

    for idx, trait in enumerate(TRAITS):
        ax = axes[idx]
        sub = history_df[history_df["trait"] == trait].sort_values("iteration")
        ax.plot(sub["iteration"], sub["train_rmse"], color="#4C72B0", label="Train")
        ax.plot(sub["iteration"], sub["validation_rmse"], color="#C44E52", label="Validation")
        best_iteration = int(sub["best_iteration"].iloc[0])
        best_val = float(sub["best_validation_rmse"].iloc[0])
        ax.axvline(best_iteration, color="black", linestyle="--", linewidth=0.9)
        ax.scatter([best_iteration], [best_val], color="black", s=12, zorder=5)
        ax.set_title(f"({chr(97 + idx)}) {TRAIT_LABELS[trait]}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.legend(frameon=False, fontsize=6.8)

    axes[-1].axis("off")
    fig.tight_layout(w_pad=0.6, h_pad=0.7)
    path = os.path.join(output_dir, "catboost_learning_curves.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_conformal_interval_example(y_true, y_pred, lower, upper, trait, output_dir, filename, n_show=80):
    """Paper-readable interval example for one trait."""
    rng = np.random.RandomState(42)
    n_show = min(n_show, len(y_true))
    idx = rng.choice(len(y_true), n_show, replace=False)
    idx = idx[np.argsort(y_pred[idx])]
    x_axis = np.arange(n_show)
    covered = (y_true[idx] >= lower[idx]) & (y_true[idx] <= upper[idx])
    coverage = float(np.mean(covered))

    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    ax.fill_between(x_axis, lower[idx], upper[idx], alpha=0.25, color="#4C72B0", label="90% interval")
    ax.plot(x_axis, y_pred[idx], color="#4C72B0", linewidth=1.0, label="Prediction")
    ax.scatter(x_axis[covered], y_true[idx][covered], color="#55A868", s=10, zorder=5, label="Covered")
    ax.scatter(x_axis[~covered], y_true[idx][~covered], color="#C44E52", s=18, marker="x", zorder=5, label="Missed")
    ax.set_xlabel("Sample, sorted by prediction")
    ax.set_ylabel("Trait score")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"{TRAIT_LABELS[trait]} interval example (coverage = {coverage:.1%})")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    path = os.path.join(output_dir, filename)
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_adaptive_interval_widths(widths_by_trait, output_dir):
    """Adaptive interval-width histograms sized for half-page inclusion."""
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(6.2, 5.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = axes.ravel()
    bin_edges = np.linspace(0.0, 1.0, 21)

    for idx, trait in enumerate(TRAITS):
        ax = axes[idx]
        widths = widths_by_trait[trait]
        mean_width = float(np.mean(widths))
        ax.hist(
            widths,
            bins=bin_edges,
            color="#4C72B0",
            edgecolor="white",
            linewidth=0.5,
            alpha=0.9,
        )
        ax.axvline(
            mean_width,
            color="#C44E52",
            linestyle="--",
            linewidth=1.2,
        )
        ax.set_title(TRAIT_LABELS[trait], pad=3)
        ax.text(
            0.97,
            0.92,
            f"Mean = {mean_width:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="x", alpha=0.18)
        ax.grid(axis="y", visible=False)

    axes[-1].axis("off")
    axes[-1].plot(
        [],
        [],
        color="#C44E52",
        linestyle="--",
        linewidth=1.2,
        label="Trait mean",
    )
    axes[-1].legend(loc="center", frameon=False)
    fig.supxlabel("Adaptive interval width")
    fig.supylabel("Number of test clips")

    path = os.path.join(output_dir, "adaptive_interval_widths.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_disjoint_adaptive_interval_widths(
    features_path, model_dir, conformal_csv, output_dir
):
    """Plot widths from the exact virtual-ensemble protocol used in Table 5.4."""
    X_test, _, y_pred_test, models = load_predictions_for_split(
        features_path, model_dir, "test"
    )
    conformal_df = pd.read_csv(conformal_csv)
    adaptive_df = conformal_df[
        conformal_df["method"] == "adaptive_disjoint"
    ].set_index("trait")

    widths_by_trait = {}
    for trait in TRAITS:
        uncertainty = get_catboost_virtual_uncertainty(models[trait], X_test)
        q_hat = float(adaptive_df.loc[trait, "q_hat"])
        lower, upper = predict_adaptive_interval(
            y_pred_test[trait], q_hat, uncertainty
        )
        widths = upper - lower
        expected_mean = float(adaptive_df.loc[trait, "mean_width"])
        if abs(np.mean(widths) - expected_mean) > 0.05:
            print(
                f"Warning: {trait}: regenerated mean width {np.mean(widths):.4f} "
                f"differs from table value {expected_mean:.4f}"
            )
        widths_by_trait[trait] = widths

    return plot_adaptive_interval_widths(widths_by_trait, output_dir)


def plot_conformal_artifacts(features_path, model_dir, output_dir, disjoint_csv=None):
    """Regenerate conformal plots used in the thesis from saved models/config.

    With disjoint_csv (the robustness disjoint_conformal_evaluation.csv behind the
    conformal table), intervals use its q_hat values and virtual-ensemble widths,
    so the examples match the reported coverage and width.
    """
    disjoint = None
    if disjoint_csv is not None and Path(disjoint_csv).exists():
        disjoint = pd.read_csv(disjoint_csv).set_index(["method", "trait"])["q_hat"]
    has_new_splits = 'train' in pd.read_csv(features_path, nrows=5)['split'].values
    cal_split_name = 'cp-calibration' if has_new_splits else 'validation'
    test_split_name = 'test' if has_new_splits else 'testing'
    _, y_cal, y_pred_cal, _ = load_predictions_for_split(features_path, model_dir, cal_split_name)
    X_test, y_test, y_pred_test, models = load_predictions_for_split(features_path, model_dir, test_split_name)

    with open(os.path.join(model_dir, "conformal_config.json"), "r") as f:
        constant_config = json.load(f)
    with open(os.path.join(model_dir, "adaptive_conformal_config.json"), "r") as f:
        adaptive_config = json.load(f)

    created = []
    adaptive_widths = {}
    for trait in TRAITS:
        if disjoint is not None:
            q_const = float(disjoint[("constant_disjoint", trait)])
            q_adapt = float(disjoint[("adaptive_disjoint", trait)])
            uncertainty = get_catboost_virtual_uncertainty(models[trait], X_test)
        else:
            q_const = constant_config["traits"][trait]["q_hat"]
            # models/residual_models is shared by every run, so it may belong to another split
            residual_path = REPO_ROOT / "models" / "residual_models" / f"residual_{trait}.cbm"
            if residual_path.exists():
                residual_model = CatBoostRegressor()
                residual_model.load_model(str(residual_path))
                uncertainty = np.maximum(residual_model.predict(X_test), 1e-6)
            else:
                uncertainty = get_catboost_virtual_uncertainty(models[trait], X_test)
            q_adapt = adaptive_config["traits"][trait]["q_hat"]
        lower_c, upper_c = predict_constant_interval(y_pred_test[trait], q_const)
        lower_a, upper_a = predict_adaptive_interval(y_pred_test[trait], q_adapt, uncertainty)
        adaptive_widths[trait] = upper_a - lower_a

        if trait == "openness":
            created.append(
                plot_conformal_interval_example(
                    y_test[trait],
                    y_pred_test[trait],
                    lower_c,
                    upper_c,
                    trait,
                    output_dir,
                    "conformal_intervals_openness.png",
                )
            )
            created.append(
                plot_conformal_interval_example(
                    y_test[trait],
                    y_pred_test[trait],
                    lower_a,
                    upper_a,
                    trait,
                    output_dir,
                    "conformal_intervals_openness_adaptive.png",
                )
            )

    created.append(plot_adaptive_interval_widths(adaptive_widths, output_dir))

    scores = np.abs(y_cal["openness"] - y_pred_cal["openness"])
    sensitivity = calibration_size_sensitivity(scores, alpha=0.10, R=30)
    created.append(plot_calibration_size_sensitivity(sensitivity, alpha=0.10, output_dir=output_dir))
    n_cal_sens = 900 if has_new_splits else 1800
    coverages = coverage_correctness_check(scores, alpha=0.10, n_cal=n_cal_sens, R=1000)
    created.append(plot_coverage_histogram(coverages, alpha=0.10, n_cal=n_cal_sens, output_dir=output_dir))
    return created


def plot_grouped_metric(comparison_df, metric, output_path, model_labels, colors):
    """Shared grouped bar plot for same-split model comparisons."""
    plot_df = comparison_df[comparison_df["trait"] != "macro_average"].copy()
    ordered_models = [model for model in model_labels if model in set(plot_df["model"])]
    x = np.arange(len(TRAITS))
    width = min(0.8 / max(len(ordered_models), 1), 0.24)
    offsets = [0.0] if len(ordered_models) == 1 else np.linspace(
        -width * (len(ordered_models) - 1) / 2,
        width * (len(ordered_models) - 1) / 2,
        len(ordered_models),
    )

    fig, ax = plt.subplots(figsize=(6.9, 3.0))
    for offset, model_name in zip(offsets, ordered_models):
        model_df = plot_df[plot_df["model"] == model_name].set_index("trait").loc[TRAITS]
        ax.bar(
            x + offset,
            model_df[metric],
            width,
            label=model_labels[model_name],
            color=colors.get(model_name, "#999999"),
            edgecolor="black",
            alpha=0.88,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([TRAIT_ABBREVIATIONS[trait] for trait in TRAITS])
    ax.set_ylabel(metric.upper() if metric != "r2" else r"$R^2$")
    ax.legend(frameon=False, ncol=len(ordered_models))
    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)
    return output_path


def plot_tabular_baselines(tabular_csv, output_dir):
    """Regenerate tabular-baseline figures from saved CSV results."""
    df = pd.read_csv(tabular_csv)
    labels = {
        "SingleTaskCatBoost": "CatBoost",
        "SingleTaskXGBoost": "XGBoost",
        "SingleTaskTabPFN": "TabPFN",
    }
    colors = {
        "SingleTaskCatBoost": "#4C72B0",
        "SingleTaskXGBoost": "#55A868",
        "SingleTaskTabPFN": "#C44E52",
    }
    created = [
        plot_grouped_metric(df, "ccc", os.path.join(output_dir, "tabular_baselines_ccc.png"), labels, colors)
    ]

    macro_df = df[df["trait"] == "macro_average"].copy().sort_values("ccc", ascending=False)
    macro_df["label"] = macro_df["model"].map(labels).fillna(macro_df["model"])
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.6))
    ordered_colors = [colors.get(model, "#999999") for model in macro_df["model"]]
    axes[0].bar(macro_df["label"], macro_df["ccc"], color=ordered_colors, edgecolor="black", alpha=0.88)
    axes[0].set_title("(a) Macro CCC")
    axes[0].set_ylabel("CCC")
    axes[1].bar(macro_df["label"], macro_df["r2"], color=ordered_colors, edgecolor="black", alpha=0.88)
    axes[1].set_title(r"(b) Macro $R^2$")
    axes[1].set_ylabel(r"$R^2$")
    fig.tight_layout()
    path = os.path.join(output_dir, "tabular_baselines_macro_summary.png")
    save_figure(fig, path)
    plt.close(fig)
    created.append(path)
    return created


def plot_trait_correlation_heatmaps(features_path, output_dir):
    """Regenerate split-wise trait-correlation heatmaps."""
    df = use_neuroticism_scale(pd.read_csv(features_path))
    target_cols = [f"target_{trait}" for trait in TRAITS]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.7))
    has_new_splits = 'train' in df['split'].values
    splits_to_plot = ["train", "validation", "test"] if has_new_splits else ["training", "validation", "testing"]
    for ax, split in zip(axes, splits_to_plot):
        corr = df[df["split"] == split][target_cols].corr()
        corr.index = [TRAIT_ABBREVIATIONS[trait] for trait in TRAITS]
        corr.columns = [TRAIT_ABBREVIATIONS[trait] for trait in TRAITS]
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            ax=ax,
            cbar=ax is axes[-1],
            cbar_kws={"label": "Pearson r"},
        )
        ax.set_title(split.capitalize())
    fig.tight_layout(w_pad=0.5)
    path = os.path.join(output_dir, "trait_correlation_heatmaps.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_prediction_error_correlation(features_path, model_dir, output_dir):
    """Regenerate test-set prediction-error correlation heatmap."""
    has_new_splits = 'train' in pd.read_csv(features_path, nrows=5)['split'].values
    test_split = 'test' if has_new_splits else 'testing'
    _, y_true, y_pred, _ = load_predictions_for_split(features_path, model_dir, test_split)
    residuals = np.column_stack([y_true[trait] - y_pred[trait] for trait in TRAITS])
    corr = pd.DataFrame(residuals, columns=[TRAIT_ABBREVIATIONS[trait] for trait in TRAITS]).corr()
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
        cbar_kws={"label": "Pearson r"},
    )
    fig.tight_layout()
    path = os.path.join(output_dir, "prediction_error_correlation.png")
    save_figure(fig, path)
    plt.close(fig)
    return path


def plot_multitask_comparison(multitask_csv, output_dir):
    """Regenerate single-task vs multitask CCC comparison."""
    df = pd.read_csv(multitask_csv)
    labels = {
        "SingleTaskCatBoost": "Single-task",
        "JointCatBoost": "Joint CatBoost",
        "MultitaskMLP": "MLP",
    }
    colors = {
        "SingleTaskCatBoost": "#4C72B0",
        "JointCatBoost": "#55A868",
        "MultitaskMLP": "#C44E52",
    }
    return plot_grouped_metric(
        df,
        "ccc",
        os.path.join(output_dir, "multitask_vs_single_task_ccc.png"),
        labels,
        colors,
    )


def main():
    parser = argparse.ArgumentParser(description="Generate additional thesis plots")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument("--model_dir", type=str, default="models/final_catboost")
    parser.add_argument("--results_dir", type=str, default="results/main_models")
    parser.add_argument("--output_dir", type=str, default="figures/model_results")
    parser.add_argument(
        "--corrected_only",
        action="store_true",
        help="Regenerate only the test scatter and disjoint adaptive-width figure.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    setup_paper_style()

    disjoint_path = (
        Path(args.results_dir).parent
        / "robustness"
        / "disjoint_conformal_evaluation.csv"
    )
    if args.corrected_only:
        if not disjoint_path.exists():
            raise FileNotFoundError(
                f"Missing disjoint conformal results: {disjoint_path}"
            )
        created = [
            plot_scatter_all_traits(args.features, args.model_dir, output_dir),
            plot_disjoint_adaptive_interval_widths(
                args.features,
                args.model_dir,
                disjoint_path,
                output_dir,
            ),
        ]
        print("Created corrected plots:")
        for path in created:
            print(path)
        return

    # Per-trait difficulty is reported on the test set (training_results.csv holds validation scores).
    y_true_test, y_pred_test = load_test_predictions(args.features, args.model_dir)
    training_df = pd.DataFrame(
        {
            "trait": TRAITS,
            "ccc": [concordance_correlation_coefficient(y_true_test[t], y_pred_test[t]) for t in TRAITS],
            "r2": [r2_score(y_true_test[t], y_pred_test[t]) for t in TRAITS],
        }
    )
    comparison_df = pd.read_csv(os.path.join(args.results_dir, "model_comparison.csv"))
    baseline_csv = os.path.join(args.results_dir, "baseline_results.csv")
    if os.path.exists(baseline_csv):
        baseline_df = pd.read_csv(baseline_csv)
        comparison_df = pd.concat([comparison_df, baseline_df], ignore_index=True)
    conformal_df = pd.read_csv(os.path.join(args.results_dir, "conformal_evaluation.csv"))

    created = [
        plot_scatter_all_traits(args.features, args.model_dir, output_dir),
        plot_learning_curves_from_history(os.path.join(args.results_dir, "catboost_learning_history.csv"), output_dir),
        plot_trait_difficulty(training_df, output_dir),
        plot_gain_over_baselines(comparison_df, output_dir),
        plot_conformal_summary(conformal_df, output_dir),
        plot_feature_importance_heatmap(args.features, args.model_dir, output_dir),
    ]
    results_parent = Path(args.results_dir).parent
    disjoint_path = results_parent / "robustness" / "disjoint_conformal_evaluation.csv"
    created.extend(plot_conformal_artifacts(args.features, args.model_dir, output_dir, disjoint_path))
    tabular_csv = results_parent / "tabular_baselines" / "tabular_model_comparison.csv"
    if tabular_csv.exists():
        created.extend(plot_tabular_baselines(tabular_csv, output_dir))
    created.append(plot_trait_correlation_heatmaps(args.features, output_dir))
    created.append(plot_prediction_error_correlation(args.features, args.model_dir, output_dir))
    multitask_csv = results_parent / "multitask" / "multitask_model_comparison.csv"
    if multitask_csv.exists():
        created.append(plot_multitask_comparison(multitask_csv, output_dir))
    if disjoint_path.exists():
        created.append(plot_disjoint_conformal_summary(pd.read_csv(disjoint_path), output_dir))
        created.append(
            plot_disjoint_adaptive_interval_widths(
                args.features, args.model_dir, disjoint_path, output_dir
            )
        )

    # Fig. 5.4(a): official-split conformal summary, kept in figures/model_results
    official_csv = REPO_ROOT / "results" / "official_split" / "robustness" / "disjoint_conformal_evaluation.csv"
    if official_csv.exists():
        created.append(plot_disjoint_conformal_summary(pd.read_csv(official_csv), REPO_ROOT / "figures" / "model_results"))

    print("Created plots:")
    for path in created:
        print(path)


if __name__ == "__main__":
    main()

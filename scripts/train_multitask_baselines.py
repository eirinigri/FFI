"""
Research driver for multitask apparent-personality baselines.

This script compares:
1. The current single-task CatBoost setup (one model per trait)
2. A joint CatBoost multiregression model (MultiRMSE)
3. A lightweight multitask MLP baseline

It also exports trait-structure diagnostics to help interpret whether
multitask learning is theoretically plausible on the First Impressions labels.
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
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting.paper import save_figure, setup_paper_style

setup_paper_style()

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


def concordance_correlation_coefficient(y_true, y_pred):
    """Compute Lin's CCC."""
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

    numerator = 2 * rho * std_true * std_pred
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    return float(numerator / (denominator + 1e-8))


def evaluate_regression(y_true, y_pred):
    """Return the core trait-wise regression metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "ccc": float(concordance_correlation_coefficient(y_true, y_pred)),
    }


def build_records(model_name, y_true, y_pred):
    """Build per-trait plus macro-average rows for a model."""
    records = []
    for idx, trait in enumerate(TRAITS):
        metrics = evaluate_regression(y_true[:, idx], y_pred[:, idx])
        records.append(
            {
                "model": model_name,
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                **metrics,
            }
        )

    macro = {
        "model": model_name,
        "trait": "macro_average",
        "trait_label": "Macro Average",
        "mae": float(np.mean([row["mae"] for row in records])),
        "rmse": float(np.mean([row["rmse"] for row in records])),
        "r2": float(np.mean([row["r2"] for row in records])),
        "ccc": float(np.mean([row["ccc"] for row in records])),
    }
    records.append(macro)
    return records


def load_dataset(features_path):
    """Load and validate features.csv."""
    df = pd.read_csv(features_path)
    required_cols = ["split", "file"] + [f"target_{trait}" for trait in TRAITS]
    missing = [column for column in required_cols if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in features CSV: {missing}")

    feature_cols = [
        column
        for column in df.columns
        if not column.startswith("target_") and column not in ["file", "split"]
    ]
    target_cols = [f"target_{trait}" for trait in TRAITS]
    return df, feature_cols, target_cols


def train_single_task_catboost(X_train, Y_train, X_val, Y_val, X_test, output_dir):
    """Train one CatBoost regressor per trait."""
    y_pred = np.zeros((len(X_test), len(TRAITS)))
    y_val_pred = np.zeros((len(X_val), len(TRAITS)))

    for idx, trait in enumerate(TRAITS):
        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            early_stopping_rounds=50,
            verbose=0,
            random_seed=42,
            train_dir=os.path.join(output_dir, f"catboost_single_{trait}"),
        )
        model.fit(
            Pool(X_train, Y_train[:, idx]),
            eval_set=Pool(X_val, Y_val[:, idx]),
            use_best_model=True,
        )
        y_val_pred[:, idx] = model.predict(X_val)
        y_pred[:, idx] = model.predict(X_test)

    return y_val_pred, y_pred


def train_joint_catboost(X_train, Y_train, X_val, Y_val, X_test, output_dir):
    """Train a single MultiRMSE CatBoost model."""
    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function="MultiRMSE",
        eval_metric="MultiRMSE",
        early_stopping_rounds=50,
        verbose=0,
        random_seed=42,
        train_dir=os.path.join(output_dir, "catboost_joint"),
    )
    model.fit(Pool(X_train, Y_train), eval_set=Pool(X_val, Y_val), use_best_model=True)
    y_val_pred = np.asarray(model.predict(X_val))
    y_pred = np.asarray(model.predict(X_test))
    return y_val_pred, y_pred


def train_multitask_mlp(X_train, Y_train, X_test):
    """Train a lightweight multitask MLP with internal early stopping."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=0.0001,
        batch_size="auto",
        learning_rate="adaptive",
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )
    model.fit(X_train_scaled, Y_train)
    y_pred = np.asarray(model.predict(X_test_scaled))
    return y_pred


def correlation_frames(df, target_cols, method, split):
    """Return long-form correlation records for one split."""
    sub = df[df["split"] == split][target_cols]
    corr = sub.corr(method=method)
    records = []
    for row_trait in TRAITS:
        for col_trait in TRAITS:
            records.append(
                {
                    "split": split,
                    "method": method,
                    "row_trait": row_trait,
                    "row_trait_label": TRAIT_LABELS[row_trait],
                    "col_trait": col_trait,
                    "col_trait_label": TRAIT_LABELS[col_trait],
                    "correlation": float(
                        corr.loc[f"target_{row_trait}", f"target_{col_trait}"]
                    ),
                }
            )
    return pd.DataFrame(records), corr


def plot_split_heatmaps(corr_mats, title, output_path):
    """Plot 3 heatmaps, one per split."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (split, corr) in zip(axes, corr_mats.items()):
        display = corr.copy()
        display.columns = [TRAIT_LABELS[trait] for trait in TRAITS]
        display.index = [TRAIT_LABELS[trait] for trait in TRAITS]
        sns.heatmap(
            display,
            annot=True,
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            fmt=".2f",
            ax=ax,
            cbar=ax is axes[-1],
        )
        ax.set_title(split.capitalize())
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def run_trait_structure_analysis(df, target_cols, data_dir, plots_dir):
    """Export trait-correlation and PCA diagnostics."""
    pearson_frames = []
    spearman_frames = []
    pearson_mats = {}
    spearman_mats = {}
    has_new_splits = 'train' in df['split'].values
    splits_to_analyze = ["train", "validation", "test"] if has_new_splits else ["training", "validation", "testing"]
    for split in splits_to_analyze:
        long_pearson, pearson = correlation_frames(df, target_cols, "pearson", split)
        long_spearman, spearman = correlation_frames(df, target_cols, "spearman", split)
        pearson_frames.append(long_pearson)
        spearman_frames.append(long_spearman)
        pearson_mats[split] = pearson
        spearman_mats[split] = spearman

    pearson_df = pd.concat(pearson_frames, ignore_index=True)
    spearman_df = pd.concat(spearman_frames, ignore_index=True)
    pearson_df.to_csv(
        os.path.join(data_dir, "trait_correlation_pearson_by_split.csv"), index=False
    )
    spearman_df.to_csv(
        os.path.join(data_dir, "trait_correlation_spearman_by_split.csv"), index=False
    )

    plot_split_heatmaps(
        pearson_mats,
        "Trait Correlations by Split (Pearson)",
        os.path.join(plots_dir, "trait_correlation_heatmaps.png"),
    )
    plot_split_heatmaps(
        spearman_mats,
        "Trait Correlations by Split (Spearman)",
        os.path.join(plots_dir, "trait_correlation_spearman_heatmaps.png"),
    )

    Y = df[target_cols].values
    Y_std = (Y - Y.mean(axis=0)) / Y.std(axis=0, ddof=0)
    _, singular_vals, vt = np.linalg.svd(Y_std, full_matrices=False)
    eigenvalues = (singular_vals ** 2) / (len(Y_std) - 1)
    explained_ratio = eigenvalues / eigenvalues.sum()
    loadings = vt.T

    pca_rows = []
    for component_idx, ratio in enumerate(explained_ratio, start=1):
        row = {
            "component": component_idx,
            "explained_variance_ratio": float(ratio),
        }
        for trait_idx, trait in enumerate(TRAITS):
            row[f"loading_{trait}"] = float(loadings[trait_idx, component_idx - 1])
        pca_rows.append(row)
    pca_df = pd.DataFrame(pca_rows)
    pca_df.to_csv(os.path.join(data_dir, "trait_pca_summary.csv"), index=False)

    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, len(explained_ratio) + 1), explained_ratio, marker="o")
    plt.xticks(range(1, len(explained_ratio) + 1))
    plt.xlabel("Principal component")
    plt.ylabel("Explained variance ratio")
    plt.title("Trait PCA Scree Plot")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure(plt.gcf(), os.path.join(plots_dir, "trait_pca_scree.png"))
    plt.close()

    pc1_loadings = pd.Series(loadings[:, 0], index=[TRAIT_LABELS[trait] for trait in TRAITS]).sort_values()
    plt.figure(figsize=(7, 4.5))
    plt.barh(pc1_loadings.index, pc1_loadings.values, color="#8172B3", edgecolor="black")
    plt.xlabel("Loading on PC1")
    plt.title("Trait PCA First-Component Loadings")
    plt.tight_layout()
    save_figure(plt.gcf(), os.path.join(plots_dir, "trait_pca_loadings.png"))
    plt.close()

    pc1_scores = Y_std @ vt[0]
    rank1_reconstruction = np.outer(pc1_scores, vt[0])
    residual = Y_std - rank1_reconstruction
    residual_corr = pd.DataFrame(
        residual, columns=[TRAIT_LABELS[trait] for trait in TRAITS]
    ).corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        residual_corr,
        annot=True,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        fmt=".2f",
    )
    plt.title("Residual Trait Correlation After Removing PC1")
    plt.tight_layout()
    save_figure(plt.gcf(), os.path.join(plots_dir, "residual_trait_correlation.png"))
    plt.close()

    return {
        "explained_variance_ratio": [float(val) for val in explained_ratio],
        "pc1_loadings": {
            trait: float(loadings[idx, 0]) for idx, trait in enumerate(TRAITS)
        },
    }


def plot_metric_comparison(comparison_df, metric, output_path):
    """Grouped bar chart for one metric across models."""
    ordered_models = ["SingleTaskCatBoost", "JointCatBoost", "MultitaskMLP"]
    plot_df = comparison_df[comparison_df["trait"] != "macro_average"].copy()
    plot_df["model"] = pd.Categorical(plot_df["model"], ordered_models, ordered=True)
    plot_df = plot_df.sort_values(["trait", "model"])

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(TRAITS))
    width = 0.24
    offsets = [-width, 0.0, width]
    colors = {
        "SingleTaskCatBoost": "#4C72B0",
        "JointCatBoost": "#55A868",
        "MultitaskMLP": "#C44E52",
    }

    for offset, model_name in zip(offsets, ordered_models):
        model_df = plot_df[plot_df["model"] == model_name]
        ax.bar(
            x + offset,
            model_df[metric],
            width,
            label=model_name,
            color=colors[model_name],
            edgecolor="black",
            alpha=0.85,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([TRAIT_LABELS[trait] for trait in TRAITS], rotation=15)
    ax.set_ylabel(metric.upper() if metric != "r2" else r"$R^2$")
    ax.set_title(f"{metric.upper() if metric != 'r2' else r'$R^2$'} by Model and Trait")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def plot_prediction_error_correlation(residual_matrix, output_path):
    """Plot test-set error correlations across traits for the single-task reference."""
    residual_df = pd.DataFrame(
        residual_matrix, columns=[TRAIT_LABELS[trait] for trait in TRAITS]
    )
    corr = residual_df.corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr,
        annot=True,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        fmt=".2f",
    )
    plt.title("Prediction Error Correlation (Single-task CatBoost, Test Set)")
    plt.tight_layout()
    save_figure(plt.gcf(), output_path)
    plt.close()


def classify_joint_outcome(single_macro_ccc, joint_macro_ccc, trait_rows):
    """Classify whether multitask learning looks promising or mixed."""
    per_trait_delta = {
        row["trait"]: row["ccc_delta_vs_single"]
        for row in trait_rows
        if row["trait"] != "macro_average"
    }
    catastrophic_drop = any(delta < -0.02 for delta in per_trait_delta.values())
    selective_gain = any(delta > 0.01 for delta in per_trait_delta.values())

    if joint_macro_ccc > single_macro_ccc and not catastrophic_drop:
        return "promising"
    if selective_gain or abs(joint_macro_ccc - single_macro_ccc) <= 0.01:
        return "mixed"
    return "not_superior"


def write_notes(output_path, summary):
    """Write a thesis-facing summary note."""
    outcome = summary["joint_catboost_outcome"]
    headline = {
        "promising": "Joint CatBoost appears promising relative to the single-task baseline.",
        "mixed": "Joint CatBoost yields a mixed outcome: some shared structure is useful, but not enough to dominate the single-task baseline cleanly.",
        "not_superior": "Joint modeling does not outperform the single-task CatBoost baseline in this feature setting.",
    }[outcome]

    lines = [
        "# Multitask Baseline Notes",
        "",
        "## Hypothesis",
        "The First Impressions labels exhibit strong shared structure, so a joint model may exploit cross-trait information more effectively than five independent regressors.",
        "",
        "## Experimental Setup",
        "- Features: 88-dimensional eGeMAPSv02 utterance-level vectors from `data/processed/features.csv`.",
        "- Official split: 6,000 training / 2,000 validation / 2,000 testing.",
        "- Compared models: single-task CatBoost, joint CatBoost (MultiRMSE), multitask MLP.",
        "- Metrics: CCC, RMSE, MAE, R^2 on the test split.",
        "",
        "## Headline Result",
        headline,
        f"- Single-task CatBoost macro CCC: {summary['single_task_macro_ccc']:.3f}",
        f"- Joint CatBoost macro CCC: {summary['joint_catboost_macro_ccc']:.3f}",
        f"- Multitask MLP macro CCC: {summary['multitask_mlp_macro_ccc']:.3f}",
        "",
        "## Interpretation Guidance",
        "- If joint CatBoost improves mostly on the most correlated traits, that supports the idea that the labels share a strong latent impression factor.",
        "- If the gains are small or mixed, the result suggests that shared label correlation does not automatically translate into better multitask prediction from this compact acoustic representation.",
        "- The MLP comparison is a lightweight cross-check; it is not a tuned deep-learning benchmark.",
    ]
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run multitask baseline experiments")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument("--output_dir", type=str, default="results/multitask")
    parser.add_argument("--plots_dir", type=str, default="figures/model_results")
    args = parser.parse_args()

    df, feature_cols, target_cols = load_dataset(args.features)
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    plots_dir = args.plots_dir
    os.makedirs(plots_dir, exist_ok=True)

    has_new_splits = 'train' in df['split'].values
    if has_new_splits:
        df_train = df[df['split'] == 'train'].reset_index(drop=True)
        df_val = df[df['split'] == 'validation'].reset_index(drop=True)
        df_test = df[df['split'] == 'test'].reset_index(drop=True)
    else:
        df_train = df[df['split'] == "training"].reset_index(drop=True)
        df_val = df[df['split'] == "validation"].reset_index(drop=True)
        df_test = df[df['split'] == "testing"].reset_index(drop=True)

    X_train = df_train[feature_cols].values
    X_val = df_val[feature_cols].values
    X_test = df_test[feature_cols].values
    Y_train = df_train[target_cols].values
    Y_val = df_val[target_cols].values
    Y_test = df_test[target_cols].values

    print("[INFO] Running trait-structure diagnostics...")
    pca_summary = run_trait_structure_analysis(df, target_cols, output_dir, plots_dir)

    print("[INFO] Training single-task CatBoost reference...")
    _, single_test_pred = train_single_task_catboost(
        X_train, Y_train, X_val, Y_val, X_test, output_dir
    )

    print("[INFO] Training joint CatBoost baseline...")
    _, joint_test_pred = train_joint_catboost(
        X_train, Y_train, X_val, Y_val, X_test, output_dir
    )

    print("[INFO] Training multitask MLP baseline...")
    mlp_test_pred = train_multitask_mlp(X_train, Y_train, X_test)

    comparison_rows = []
    comparison_rows.extend(build_records("SingleTaskCatBoost", Y_test, single_test_pred))
    comparison_rows.extend(build_records("JointCatBoost", Y_test, joint_test_pred))
    comparison_rows.extend(build_records("MultitaskMLP", Y_test, mlp_test_pred))
    comparison_df = pd.DataFrame(comparison_rows)

    single_rows = comparison_df[comparison_df["model"] == "SingleTaskCatBoost"][
        ["trait", "ccc", "r2"]
    ].rename(columns={"ccc": "single_ccc", "r2": "single_r2"})
    comparison_df = comparison_df.merge(single_rows, on="trait", how="left")
    comparison_df["ccc_delta_vs_single"] = comparison_df["ccc"] - comparison_df["single_ccc"]
    comparison_df["r2_delta_vs_single"] = comparison_df["r2"] - comparison_df["single_r2"]
    comparison_df.to_csv(os.path.join(output_dir, "multitask_model_comparison.csv"), index=False)

    plot_metric_comparison(
        comparison_df, "ccc", os.path.join(plots_dir, "multitask_vs_single_task_ccc.png")
    )
    plot_metric_comparison(
        comparison_df, "r2", os.path.join(plots_dir, "multitask_vs_single_task_r2.png")
    )

    test_residuals = Y_test - single_test_pred
    plot_prediction_error_correlation(
        test_residuals, os.path.join(plots_dir, "prediction_error_correlation.png")
    )

    trait_rows = comparison_df[comparison_df["model"] == "JointCatBoost"].to_dict("records")
    single_macro_ccc = float(
        comparison_df[
            (comparison_df["model"] == "SingleTaskCatBoost")
            & (comparison_df["trait"] == "macro_average")
        ]["ccc"].iloc[0]
    )
    joint_macro_ccc = float(
        comparison_df[
            (comparison_df["model"] == "JointCatBoost")
            & (comparison_df["trait"] == "macro_average")
        ]["ccc"].iloc[0]
    )
    mlp_macro_ccc = float(
        comparison_df[
            (comparison_df["model"] == "MultitaskMLP")
            & (comparison_df["trait"] == "macro_average")
        ]["ccc"].iloc[0]
    )
    outcome = classify_joint_outcome(single_macro_ccc, joint_macro_ccc, trait_rows)

    summary = {
        "features_path": args.features,
        "output_dir": output_dir,
        "n_features": len(feature_cols),
        "split_sizes": {
            "training": int(len(df_train)),
            "validation": int(len(df_val)),
            "testing": int(len(df_test)),
        },
        "trait_labels": TRAIT_LABELS,
        "single_task_macro_ccc": single_macro_ccc,
        "joint_catboost_macro_ccc": joint_macro_ccc,
        "multitask_mlp_macro_ccc": mlp_macro_ccc,
        "joint_catboost_outcome": outcome,
        "acceptance_rule": {
            "primary": "higher macro-average CCC than single-task CatBoost",
            "secondary": "no per-trait CCC drop worse than -0.02 unless offset by clear gains elsewhere",
        },
        "trait_structure": pca_summary,
    }
    with open(os.path.join(output_dir, "multitask_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    write_notes(os.path.join(output_dir, "MULTITASK_BASELINE_NOTES.md"), summary)

    print("[OK] Saved outputs to", output_dir)
    print(comparison_df[["model", "trait", "ccc", "rmse", "r2"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""
Research driver for single-task tabular baselines on First Impressions audio.

This script compares:
1. Single-task CatBoost (current thesis baseline)
2. Single-task XGBoost
3. Single-task TabPFN regressor

All models use the official training / validation / testing split and export the
same trait-wise metrics used throughout the project.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kaf10-matplotlib")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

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
    """Return the core regression metrics."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "ccc": float(concordance_correlation_coefficient(y_true, y_pred)),
    }


def build_records(model_name, y_true, y_pred, fit_seconds):
    """Build per-trait and macro-average rows."""
    rows = []
    for idx, trait in enumerate(TRAITS):
        metrics = evaluate_regression(y_true[:, idx], y_pred[:, idx])
        rows.append(
            {
                "model": model_name,
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "fit_seconds": float(fit_seconds),
                **metrics,
            }
        )

    rows.append(
        {
            "model": model_name,
            "trait": "macro_average",
            "trait_label": "Macro Average",
            "fit_seconds": float(fit_seconds),
            "mae": float(np.mean([row["mae"] for row in rows])),
            "rmse": float(np.mean([row["rmse"] for row in rows])),
            "r2": float(np.mean([row["r2"] for row in rows])),
            "ccc": float(np.mean([row["ccc"] for row in rows])),
        }
    )
    return rows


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
    fit_start = time.time()

    for idx, trait in enumerate(TRAITS):
        train_dir = os.path.join(output_dir, f"catboost_{trait}")
        os.makedirs(train_dir, exist_ok=True)
        model = CatBoostRegressor(
            iterations=1000,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            early_stopping_rounds=50,
            verbose=0,
            random_seed=42,
            train_dir=train_dir,
        )
        model.fit(
            Pool(X_train, Y_train[:, idx]),
            eval_set=Pool(X_val, Y_val[:, idx]),
            use_best_model=True,
        )
        y_pred[:, idx] = model.predict(X_test)

    return y_pred, time.time() - fit_start


def train_single_task_xgboost(X_train, Y_train, X_val, Y_val, X_test):
    """Train one XGBoost regressor per trait."""
    y_pred = np.zeros((len(X_test), len(TRAITS)))
    fit_start = time.time()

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
        y_pred[:, idx] = model.predict(X_test)

    return y_pred, time.time() - fit_start


def train_single_task_tabpfn(X_train, Y_train, X_test, output_dir):
    """Train one TabPFN regressor per trait."""
    cache_dir = os.path.join(output_dir, "tabpfn_cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", cache_dir)
    os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "true")

    from tabpfn import TabPFNRegressor

    y_pred = np.zeros((len(X_test), len(TRAITS)))
    fit_start = time.time()

    for idx, _trait in enumerate(TRAITS):
        model = TabPFNRegressor(
            device="cpu",
            n_estimators=8,
            random_state=42,
        )
        model.fit(X_train, Y_train[:, idx])
        y_pred[:, idx] = model.predict(X_test)

    return y_pred, time.time() - fit_start


def plot_metric_comparison(comparison_df, metric, output_path):
    """Grouped bar chart for one metric across models."""
    preferred_order = [
        "SingleTaskCatBoost",
        "SingleTaskXGBoost",
        "SingleTaskTabPFN",
    ]
    ordered_models = [
        model for model in preferred_order if model in set(comparison_df["model"])
    ]
    plot_df = comparison_df[comparison_df["trait"] != "macro_average"].copy()

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(TRAITS))
    width = min(0.8 / max(len(ordered_models), 1), 0.24)
    if len(ordered_models) == 1:
        offsets = [0.0]
    else:
        offsets = np.linspace(
            -width * (len(ordered_models) - 1) / 2,
            width * (len(ordered_models) - 1) / 2,
            len(ordered_models),
        )
    colors = {
        "SingleTaskCatBoost": "#4C72B0",
        "SingleTaskXGBoost": "#55A868",
        "SingleTaskTabPFN": "#C44E52",
    }

    for offset, model_name in zip(offsets, ordered_models):
        model_df = (
            plot_df[plot_df["model"] == model_name]
            .set_index("trait")
            .loc[TRAITS]
            .reset_index()
        )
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


def plot_macro_summary(comparison_df, output_path):
    """Compact macro-level comparison across models."""
    macro_df = (
        comparison_df[comparison_df["trait"] == "macro_average"]
        .copy()
        .sort_values("ccc", ascending=False)
    )
    model_labels = {
        "SingleTaskCatBoost": "CatBoost",
        "SingleTaskXGBoost": "XGBoost",
        "SingleTaskTabPFN": "TabPFN",
    }
    macro_df["model_label"] = macro_df["model"].map(model_labels).fillna(macro_df["model"])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    colors = {"CatBoost": "#4C72B0", "XGBoost": "#55A868", "TabPFN": "#C44E52"}
    ordered_labels = macro_df["model_label"].tolist()
    ordered_colors = [colors.get(label, "#999999") for label in ordered_labels]

    axes[0].bar(ordered_labels, macro_df["ccc"], color=ordered_colors, edgecolor="black", alpha=0.88)
    axes[0].set_ylabel("Macro CCC")
    axes[0].set_title("Macro CCC")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(ordered_labels, macro_df["r2"], color=ordered_colors, edgecolor="black", alpha=0.88)
    axes[1].set_ylabel(r"Macro $R^2$")
    axes[1].set_title(r"Macro $R^2$")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Macro-Level Comparison of Tabular Regressors", fontsize=13)
    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def plot_delta_vs_catboost(comparison_df, metric, output_path):
    """Plot per-trait delta relative to CatBoost for non-CatBoost models."""
    plot_df = comparison_df[
        (comparison_df["trait"] != "macro_average")
        & (comparison_df["model"] != "SingleTaskCatBoost")
    ].copy()
    if plot_df.empty:
        return

    delta_col = f"{metric}_delta_vs_catboost"
    preferred_order = ["SingleTaskXGBoost", "SingleTaskTabPFN"]
    ordered_models = [model for model in preferred_order if model in set(plot_df["model"])]
    colors = {"SingleTaskXGBoost": "#55A868", "SingleTaskTabPFN": "#C44E52"}

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(TRAITS))
    width = min(0.8 / max(len(ordered_models), 1), 0.28)
    offsets = [0.0] if len(ordered_models) == 1 else np.linspace(
        -width * (len(ordered_models) - 1) / 2,
        width * (len(ordered_models) - 1) / 2,
        len(ordered_models),
    )

    for offset, model_name in zip(offsets, ordered_models):
        model_df = (
            plot_df[plot_df["model"] == model_name]
            .set_index("trait")
            .loc[TRAITS]
            .reset_index()
        )
        ax.bar(
            x + offset,
            model_df[delta_col],
            width,
            label=model_name.replace("SingleTask", ""),
            color=colors[model_name],
            edgecolor="black",
            alpha=0.85,
        )

    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([TRAIT_LABELS[trait] for trait in TRAITS], rotation=15)
    ylabel = "CCC Delta vs CatBoost" if metric == "ccc" else r"$R^2$ Delta vs CatBoost"
    title = "Trait-Wise Delta Relative to CatBoost" if metric == "ccc" else r"Trait-Wise $R^2$ Delta Relative to CatBoost"
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def write_notes(output_path, summary):
    """Write a compact thesis-facing note."""
    ranking = summary["macro_ccc_ranking"]
    lines = [
        "# Tabular Baseline Notes",
        "",
        "## Compared Models",
        "- Single-task CatBoost (current thesis baseline)",
        "- Single-task XGBoost",
        "- Single-task TabPFN regressor",
        "",
        "## Experimental Setup",
            "- Features: 88-dimensional eGeMAPSv02 utterance-level vectors from `data/processed/features.csv`.",
        "- Official split: 6,000 training / 2,000 validation / 2,000 testing.",
        "- Metrics: CCC, RMSE, MAE, R^2 on the official test split.",
        "- Validation split used only for early stopping in CatBoost and XGBoost.",
        "",
        "## Macro CCC Ranking",
    ]
    for idx, item in enumerate(ranking, start=1):
        lines.append(f"{idx}. {item['model']}: {item['ccc']:.3f}")

    skipped = summary.get("skipped_models", {})
    if skipped:
        lines.extend(["", "## Skipped Models"])
        for model_name, reason in skipped.items():
            lines.append(f"- {model_name}: {reason}")

    lines.extend(
        [
            "",
            "## Interpretation",
            "- If XGBoost ties or beats CatBoost, the gain likely comes from a different tree-growing and regularization profile rather than from a different feature representation.",
            "- If TabPFN is competitive, it suggests that this dataset lies in a regime where modern tabular foundation models are genuinely worth considering.",
            "- If CatBoost remains strongest, the result supports keeping the current thesis model as the main baseline and treating the new models as informative but not superior alternatives.",
        ]
    )

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run tabular baseline experiments")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument(
        "--output_dir", type=str, default="results/tabular_baselines"
    )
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

    print("[INFO] Training single-task CatBoost baseline...")
    cat_pred, cat_seconds = train_single_task_catboost(
        X_train, Y_train, X_val, Y_val, X_test, output_dir
    )

    print("[INFO] Training single-task XGBoost baseline...")
    xgb_pred, xgb_seconds = train_single_task_xgboost(
        X_train, Y_train, X_val, Y_val, X_test
    )

    comparison_rows = []
    comparison_rows.extend(
        build_records("SingleTaskCatBoost", Y_test, cat_pred, cat_seconds)
    )
    comparison_rows.extend(
        build_records("SingleTaskXGBoost", Y_test, xgb_pred, xgb_seconds)
    )
    skipped_models = {}

    try:
        print("[INFO] Training single-task TabPFN baseline...")
        tabpfn_pred, tabpfn_seconds = train_single_task_tabpfn(
            X_train, Y_train, X_test, output_dir
        )
        comparison_rows.extend(
            build_records("SingleTaskTabPFN", Y_test, tabpfn_pred, tabpfn_seconds)
        )
    except Exception as exc:  # noqa: BLE001
        skipped_models["SingleTaskTabPFN"] = str(exc).splitlines()[0]
        print("[WARN] Skipping TabPFN:", skipped_models["SingleTaskTabPFN"])

    comparison_df = pd.DataFrame(comparison_rows)

    cat_rows = comparison_df[comparison_df["model"] == "SingleTaskCatBoost"][
        ["trait", "ccc", "r2"]
    ].rename(columns={"ccc": "catboost_ccc", "r2": "catboost_r2"})
    comparison_df = comparison_df.merge(cat_rows, on="trait", how="left")
    comparison_df["ccc_delta_vs_catboost"] = (
        comparison_df["ccc"] - comparison_df["catboost_ccc"]
    )
    comparison_df["r2_delta_vs_catboost"] = (
        comparison_df["r2"] - comparison_df["catboost_r2"]
    )
    comparison_df.to_csv(
        os.path.join(output_dir, "tabular_model_comparison.csv"), index=False
    )

    plot_metric_comparison(
        comparison_df,
        "ccc",
        os.path.join(plots_dir, "tabular_baselines_ccc.png"),
    )
    plot_metric_comparison(
        comparison_df,
        "r2",
        os.path.join(plots_dir, "tabular_baselines_r2.png"),
    )
    plot_macro_summary(
        comparison_df,
        os.path.join(plots_dir, "tabular_baselines_macro_summary.png"),
    )
    plot_delta_vs_catboost(
        comparison_df,
        "ccc",
        os.path.join(plots_dir, "tabular_baselines_ccc_delta.png"),
    )
    plot_delta_vs_catboost(
        comparison_df,
        "r2",
        os.path.join(plots_dir, "tabular_baselines_r2_delta.png"),
    )

    macro_rows = (
        comparison_df[comparison_df["trait"] == "macro_average"][["model", "ccc", "rmse", "mae", "r2", "fit_seconds"]]
        .sort_values("ccc", ascending=False)
        .to_dict("records")
    )

    summary = {
        "features_path": args.features,
        "output_dir": output_dir,
        "n_features": len(feature_cols),
        "split_sizes": {
            "training": int(len(df_train)),
            "validation": int(len(df_val)),
            "testing": int(len(df_test)),
        },
        "macro_ccc_ranking": macro_rows,
        "skipped_models": skipped_models,
        "trait_labels": TRAIT_LABELS,
    }
    with open(
        os.path.join(output_dir, "tabular_model_summary.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(summary, handle, indent=2)

    write_notes(os.path.join(output_dir, "TABULAR_BASELINE_NOTES.md"), summary)

    print("[OK] Saved outputs to", output_dir)
    print(
        comparison_df[["model", "trait", "ccc", "rmse", "r2"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()

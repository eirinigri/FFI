"""
Generate additional thesis-friendly plots from existing training artifacts.

This script does not retrain models. It reads saved CSVs and CatBoost models to
produce a few compact summary figures that are easier to use in a thesis than
raw per-trait artifact dumps.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostRegressor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
    "neuroticism": "Non-Neuroticism",
}


def plot_trait_difficulty(training_df, output_dir):
    """Plot CatBoost performance per trait using CCC and R^2."""
    df = training_df.copy()
    df["trait_label"] = df["trait"].map(TRAIT_LABELS)
    df = df.sort_values("ccc", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(df["trait_label"], df["ccc"], color="#4C72B0", edgecolor="black")
    axes[0].set_title("Trait Difficulty by CCC")
    axes[0].set_ylabel("CCC")
    axes[0].set_ylim(0, max(0.55, df["ccc"].max() + 0.05))
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(df["trait_label"], df["r2"], color="#55A868", edgecolor="black")
    axes[1].set_title("Trait Difficulty by $R^2$")
    axes[1].set_ylabel("$R^2$")
    axes[1].set_ylim(0, max(0.4, df["r2"].max() + 0.05))
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Audio-Only CatBoost Performance by Trait", fontsize=14)
    fig.tight_layout()
    path = os.path.join(output_dir, "trait_difficulty_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_gain_over_baselines(comparison_df, output_dir):
    """Plot CatBoost gains over Ridge and DummyMean as a heatmap."""
    pivot = comparison_df.pivot(index="trait", columns="model", values="ccc")
    gains = pd.DataFrame({
        "vs DummyMean": pivot["CatBoost"] - pivot["DummyMean"],
        "vs Ridge": pivot["CatBoost"] - pivot["Ridge"],
    })
    gains.index = [TRAIT_LABELS[trait] for trait in gains.index]

    plt.figure(figsize=(6.5, 4.8))
    sns.heatmap(
        gains,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": "CCC gain"},
    )
    plt.title("CatBoost Improvement Over Baselines")
    plt.tight_layout()
    path = os.path.join(output_dir, "catboost_gain_over_baselines.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def plot_conformal_summary(conformal_df, output_dir):
    """Compare conformal calibration methods on coverage and width."""
    df = conformal_df.copy()
    df["trait_label"] = df["trait"].map(TRAIT_LABELS)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(TRAITS))
    width = 0.36

    const = df[df["method"] == "constant"].set_index("trait").loc[TRAITS]
    adap = df[df["method"] == "adaptive"].set_index("trait").loc[TRAITS]

    axes[0].bar(x - width / 2, const["coverage"], width, label="Constant", color="#4C72B0")
    axes[0].bar(x + width / 2, adap["coverage"], width, label="Adaptive", color="#C44E52")
    axes[0].axhline(0.90, linestyle="--", color="black", linewidth=1.2, label="Target 90%")
    axes[0].set_title("Conformal Coverage on Test Set")
    axes[0].set_ylabel("Coverage")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([TRAIT_LABELS[t] for t in TRAITS], rotation=15)
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(x - width / 2, const["mean_width"], width, label="Constant", color="#4C72B0")
    axes[1].bar(x + width / 2, adap["mean_width"], width, label="Adaptive", color="#C44E52")
    axes[1].set_title("Conformal Mean Interval Width")
    axes[1].set_ylabel("Mean interval width")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([TRAIT_LABELS[t] for t in TRAITS], rotation=15)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("Constant vs Adaptive Conformal Prediction", fontsize=14)
    fig.tight_layout()
    path = os.path.join(output_dir, "conformal_summary_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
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
    top_features = importance_df.max(axis=1).sort_values(ascending=False).head(top_n).index
    heatmap_df = importance_df.loc[top_features, TRAITS]
    heatmap_df.columns = [TRAIT_LABELS[trait] for trait in TRAITS]

    plt.figure(figsize=(10, 6.5))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".2f",
        cmap="mako",
        linewidths=0.4,
        cbar_kws={"label": "Feature importance"},
    )
    plt.title(f"Top {top_n} Acoustic Features Across Traits")
    plt.xlabel("Trait")
    plt.ylabel("Feature")
    plt.tight_layout()
    path = os.path.join(output_dir, "feature_importance_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate additional thesis plots")
    parser.add_argument("--features", type=str, default="data/processed/features.csv")
    parser.add_argument("--model_dir", type=str, default="models/final_catboost")
    parser.add_argument("--results_dir", type=str, default="results/main_models")
    parser.add_argument("--output_dir", type=str, default="figures/model_results")
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    training_df = pd.read_csv(os.path.join(args.results_dir, "training_results.csv"))
    comparison_df = pd.read_csv(os.path.join(args.results_dir, "model_comparison.csv"))
    conformal_df = pd.read_csv(os.path.join(args.results_dir, "conformal_evaluation.csv"))

    created = [
        plot_trait_difficulty(training_df, output_dir),
        plot_gain_over_baselines(comparison_df, output_dir),
        plot_conformal_summary(conformal_df, output_dir),
        plot_feature_importance_heatmap(args.features, args.model_dir, output_dir),
    ]

    print("Created plots:")
    for path in created:
        print(path)


if __name__ == "__main__":
    main()

"""Plotting helpers for the FFI thesis project."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_scatter_ccc(y_true, y_pred, trait_name, ccc, output_dir, trait_labels):
    """Generate a scatter plot with CCC annotation for a single trait."""
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, edgecolors="none", s=20)

    min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Perfect prediction",
    )

    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min_val, max_val, 100)
    plt.plot(x_line, p(x_line), "b-", linewidth=2, label=f"Fit (slope={z[0]:.2f})")

    plt.xlabel("Actual", fontsize=12)
    plt.ylabel("Predicted", fontsize=12)
    plt.title(f"{trait_labels[trait_name]} - CCC: {ccc:.3f}", fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plot_path = os.path.join(output_dir, f"scatter_{trait_name}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    return plot_path


def plot_all_trait_scatter(
    y_true_dict, y_pred_dict, output_dir, traits, trait_labels, ccc_fn
):
    """Render all trait scatter plots in a single figure for thesis use."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, trait in enumerate(traits):
        ax = axes[idx]
        y_true = np.asarray(y_true_dict[trait])
        y_pred = np.asarray(y_pred_dict[trait])
        ccc = ccc_fn(y_true, y_pred)

        ax.scatter(y_true, y_pred, alpha=0.35, edgecolors="none", s=18)
        min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
        max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.5)
        ax.set_title(f"{trait_labels[trait]} ({ccc:.3f})", fontsize=11)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.grid(True, alpha=0.3)

    axes[-1].axis("off")
    fig.suptitle("CatBoost Predictions vs Ground Truth", fontsize=15)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, "scatter_all_traits.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def plot_correlation_matrix(df, output_dir, traits, trait_labels):
    """Plot the correlation matrix of the target traits."""
    plt.figure(figsize=(10, 8))
    target_cols = [f"target_{trait}" for trait in traits]
    corr_matrix = df[target_cols].corr()
    corr_matrix.columns = [trait_labels[trait] for trait in traits]
    corr_matrix.index = [trait_labels[trait] for trait in traits]

    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        fmt=".2f",
    )
    plt.title("Correlation Matrix Between Personality Traits", fontsize=14)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "correlation_matrix.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    return plot_path


def plot_feature_importance(
    model, feature_names, trait_name, output_dir, trait_labels, top_n=20
):
    """Plot the top-N CatBoost feature importances for a trait."""
    plt.figure(figsize=(10, 8))
    importance = model.get_feature_importance()
    indices = np.argsort(importance)[-top_n:]

    plt.barh(range(len(indices)), importance[indices], align="center")
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel("Feature importance")
    plt.title(f"Top {top_n} Features for {trait_labels[trait_name]}")
    plt.tight_layout()

    plot_path = os.path.join(output_dir, f"feature_importance_{trait_name}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    return plot_path


def plot_residuals(y_true_dict, y_pred_dict, output_dir, traits, trait_labels):
    """Plot residual distributions across traits."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, trait in enumerate(traits):
        residuals = np.asarray(y_true_dict[trait]) - np.asarray(y_pred_dict[trait])
        axes[idx].hist(residuals, bins=30, edgecolor="black", alpha=0.7)
        axes[idx].axvline(x=0, color="r", linestyle="--", linewidth=2)
        axes[idx].set_title(f"{trait_labels[trait]} (mu={np.mean(residuals):.3f})")
        axes[idx].set_xlabel("Residual (actual - predicted)")
        axes[idx].set_ylabel("Frequency")

    axes[-1].axis("off")
    plt.suptitle("Residual Distributions", fontsize=14)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "residual_distributions.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    return plot_path


def plot_trait_distributions(df, output_dir, traits, trait_labels):
    """Plot the target score distributions across the full dataset."""
    plt.figure(figsize=(12, 6))
    data = [df[f"target_{trait}"].values for trait in traits]
    labels = [trait_labels[trait] for trait in traits]

    bp = plt.boxplot(data, tick_labels=labels, patch_artist=True)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    plt.ylabel("Score")
    plt.title("Personality Trait Score Distributions")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plot_path = os.path.join(output_dir, "trait_distributions.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    return plot_path


def plot_cv_results(cv_results, output_dir, traits, trait_labels):
    """Plot cross-validation results for each trait."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax1 = axes[0]
    for trait in traits:
        ax1.plot(
            range(1, len(cv_results[trait]["ccc"]) + 1),
            cv_results[trait]["ccc"],
            marker="o",
            label=trait_labels[trait],
        )
    ax1.set_xlabel("Fold")
    ax1.set_ylabel("CCC")
    ax1.set_title("CCC Across Cross-Validation Folds")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    x = np.arange(len(traits))
    width = 0.35
    avg_ccc = [np.mean(cv_results[trait]["ccc"]) for trait in traits]
    avg_rmse = [np.mean(cv_results[trait]["rmse"]) for trait in traits]

    ax2.bar(x - width / 2, avg_ccc, width, label="CCC", color="steelblue")
    ax2.bar(x + width / 2, avg_rmse, width, label="RMSE", color="coral")
    ax2.set_ylabel("Score")
    ax2.set_title("Average CV Metrics per Trait")
    ax2.set_xticks(x)
    ax2.set_xticklabels([trait_labels[trait] for trait in traits], rotation=15)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "cv_results.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    return plot_path


def plot_baseline_comparison(comparison_df, output_path, traits, trait_labels):
    """Compare CatBoost against lightweight baselines for thesis reporting."""
    model_order = ["DummyMean", "Ridge", "CatBoost"]
    comparison_df = comparison_df.copy()
    comparison_df["model"] = pd.Categorical(
        comparison_df["model"], categories=model_order, ordered=True
    )
    comparison_df = comparison_df.sort_values(["trait", "model"])

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    x = np.arange(len(traits))
    width = 0.24
    offsets = [-width, 0.0, width]

    for offset, model_name in zip(offsets, model_order):
        model_df = comparison_df[comparison_df["model"] == model_name]
        axes[0].bar(
            x + offset,
            model_df["ccc"],
            width,
            label=model_name,
            edgecolor="black",
            alpha=0.8,
        )
        axes[1].bar(
            x + offset,
            model_df["rmse"],
            width,
            label=model_name,
            edgecolor="black",
            alpha=0.8,
        )

    axes[0].set_title("CCC Comparison: CatBoost vs Baselines")
    axes[0].set_ylabel("CCC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([trait_labels[trait] for trait in traits], rotation=15)
    axes[0].grid(True, alpha=0.3, axis="y")
    axes[0].legend()

    axes[1].set_title("RMSE Comparison: CatBoost vs Baselines")
    axes[1].set_ylabel("RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([trait_labels[trait] for trait in traits], rotation=15)
    axes[1].grid(True, alpha=0.3, axis="y")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return output_path


def plot_learning_curves(history_by_trait, output_dir, traits, trait_labels):
    """Plot CatBoost learning curves for each trait."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()

    for idx, trait in enumerate(traits):
        ax = axes[idx]
        history = history_by_trait[trait]
        train_rmse = history["learn"]
        val_rmse = history["validation"]
        epochs = np.arange(1, len(train_rmse) + 1)

        ax.plot(epochs, train_rmse, label="Train RMSE", color="#4C72B0", linewidth=1.6)
        ax.plot(epochs, val_rmse, label="Validation RMSE", color="#C44E52", linewidth=1.6)

        best_iteration = history["best_iteration"] + 1
        best_val = history["best_validation_rmse"]
        ax.axvline(best_iteration, linestyle="--", color="black", linewidth=1.0)
        ax.scatter([best_iteration], [best_val], color="black", s=24, zorder=5)

        ax.set_title(trait_labels[trait], fontsize=11)
        ax.set_xlabel("Boosting iteration")
        ax.set_ylabel("RMSE")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    axes[-1].axis("off")
    fig.suptitle("CatBoost Learning Curves by Trait", fontsize=15)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, "catboost_learning_curves.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def plot_early_stopping_summary(history_by_trait, output_dir, traits, trait_labels):
    """Summarize best iteration and validation RMSE per trait."""
    labels = [trait_labels[trait] for trait in traits]
    best_iterations = [history_by_trait[trait]["best_iteration"] + 1 for trait in traits]
    best_rmse = [history_by_trait[trait]["best_validation_rmse"] for trait in traits]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(traits))

    axes[0].bar(x, best_iterations, color="#8172B3", edgecolor="black", alpha=0.85)
    axes[0].set_title("Best Iteration by Trait")
    axes[0].set_ylabel("Iteration")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, best_rmse, color="#55A868", edgecolor="black", alpha=0.85)
    axes[1].set_title("Best Validation RMSE by Trait")
    axes[1].set_ylabel("Validation RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Training Process Summary", fontsize=14)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, "early_stopping_summary.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return plot_path

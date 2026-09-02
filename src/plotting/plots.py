"""Plotting helpers for the FFI thesis project."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/kaf10-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.plotting.paper import save_figure, setup_paper_style, simplify_feature_name


setup_paper_style()


def plot_scatter_ccc(y_true, y_pred, trait_name, ccc, output_dir, trait_labels):
    """Generate a scatter plot with CCC annotation for a single trait."""
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.scatter(y_true, y_pred, alpha=0.35, edgecolors="none", s=10, rasterized=True)
    ax.plot([0, 1], [0, 1], color="#C44E52", linestyle="--", linewidth=1.2, label="Perfect prediction")

    z = np.polyfit(y_true, y_pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(0, 1, 100)
    ax.plot(x_line, p(x_line), color="#4C72B0", linewidth=1.2, label=f"Fit slope = {z[0]:.2f}")

    ax.set_xlabel("Actual score")
    ax.set_ylabel("Predicted score")
    ax.set_title(f"{trait_labels[trait_name]} (CCC = {ccc:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left")

    plot_path = os.path.join(output_dir, f"scatter_{trait_name}.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_all_trait_scatter(
    y_true_dict, y_pred_dict, output_dir, traits, trait_labels, ccc_fn
):
    """Render all trait scatter plots in a single figure for thesis use."""
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.6), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, trait in enumerate(traits):
        ax = axes[idx]
        y_true = np.asarray(y_true_dict[trait])
        y_pred = np.asarray(y_pred_dict[trait])
        ccc = ccc_fn(y_true, y_pred)

        ax.hexbin(
            y_true,
            y_pred,
            gridsize=28,
            extent=(0, 1, 0, 1),
            mincnt=1,
            cmap="Blues",
            linewidths=0,
        )
        ax.plot([0, 1], [0, 1], color="#C44E52", linestyle="--", linewidth=0.9)
        ax.set_title(f"({chr(97 + idx)}) {trait_labels[trait]}\nCCC = {ccc:.3f}")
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

    plot_path = os.path.join(output_dir, "scatter_all_traits.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_correlation_matrix(df, output_dir, traits, trait_labels):
    """Plot the correlation matrix of the target traits."""
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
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
        ax=ax,
        cbar_kws={"label": "Pearson r"},
    )
    ax.set_title("Trait Correlation Matrix")
    fig.tight_layout()

    plot_path = os.path.join(output_dir, "correlation_matrix.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_feature_importance(
    model, feature_names, trait_name, output_dir, trait_labels, top_n=20
):
    """Plot the top-N CatBoost feature importances for a trait."""
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    importance = model.get_feature_importance()
    indices = np.argsort(importance)[-top_n:]
    labels = [simplify_feature_name(feature_names[i]) for i in indices]

    ax.barh(range(len(indices)), importance[indices], align="center", color="#4C72B0", edgecolor="black")
    ax.set_yticks(range(len(indices)), labels)
    ax.set_xlabel("Feature importance")
    ax.set_title(f"Top {top_n}: {trait_labels[trait_name]}")
    fig.tight_layout()

    plot_path = os.path.join(output_dir, f"feature_importance_{trait_name}.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_residuals(y_true_dict, y_pred_dict, output_dir, traits, trait_labels):
    """Plot residual distributions across traits."""
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.6), sharex=True)
    axes = axes.flatten()

    for idx, trait in enumerate(traits):
        residuals = np.asarray(y_true_dict[trait]) - np.asarray(y_pred_dict[trait])
        axes[idx].hist(residuals, bins=30, edgecolor="white", alpha=0.85, color="#4C72B0")
        axes[idx].axvline(x=0, color="#C44E52", linestyle="--", linewidth=1.1)
        axes[idx].set_title(f"({chr(97 + idx)}) {trait_labels[trait]}\nmean = {np.mean(residuals):.3f}")
        axes[idx].set_xlabel("Residual")
        axes[idx].set_ylabel("Count")

    axes[-1].axis("off")
    fig.tight_layout(w_pad=0.6, h_pad=0.7)

    plot_path = os.path.join(output_dir, "residual_distributions.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_trait_distributions(df, output_dir, traits, trait_labels):
    """Plot the target score distributions across the full dataset."""
    fig, ax = plt.subplots(figsize=(6.0, 3.3))
    data = [df[f"target_{trait}"].values for trait in traits]
    labels = [trait_labels[trait] for trait in traits]

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True)
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#CCB974"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, "trait_distributions.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_cv_results(cv_results, output_dir, traits, trait_labels):
    """Plot cross-validation results for each trait."""
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))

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
    ax1.set_title("(a) CCC by fold")
    ax1.legend(frameon=False, ncol=1)

    ax2 = axes[1]
    x = np.arange(len(traits))
    width = 0.35
    avg_ccc = [np.mean(cv_results[trait]["ccc"]) for trait in traits]
    avg_rmse = [np.mean(cv_results[trait]["rmse"]) for trait in traits]

    ax2.bar(x - width / 2, avg_ccc, width, label="CCC", color="#4C72B0", edgecolor="black")
    ax2.bar(x + width / 2, avg_rmse, width, label="RMSE", color="#DD8452", edgecolor="black")
    ax2.set_ylabel("Score")
    ax2.set_title("(b) Mean CV metrics")
    ax2.set_xticks(x)
    ax2.set_xticklabels([trait_labels[trait] for trait in traits], rotation=15)
    ax2.legend(frameon=False)

    fig.tight_layout()
    plot_path = os.path.join(output_dir, "cv_results.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_baseline_comparison(comparison_df, output_path, traits, trait_labels):
    """Compare CatBoost against lightweight baselines for thesis reporting."""
    model_order = ["DummyMean", "Ridge", "CatBoost"]
    comparison_df = comparison_df.copy()
    comparison_df["model"] = pd.Categorical(
        comparison_df["model"], categories=model_order, ordered=True
    )
    comparison_df = comparison_df.sort_values(["trait", "model"])

    fig, axes = plt.subplots(2, 1, figsize=(6.9, 4.6), sharex=True)
    x = np.arange(len(traits))
    width = 0.24
    offsets = [-width, 0.0, width]

    for offset, model_name in zip(offsets, model_order):
        model_df = comparison_df[comparison_df["model"] == model_name]
        axes[0].bar(x + offset, model_df["ccc"], width, label=model_name, edgecolor="black", alpha=0.85)
        axes[1].bar(x + offset, model_df["rmse"], width, label=model_name, edgecolor="black", alpha=0.85)

    axes[0].set_title("(a) CCC")
    axes[0].set_ylabel("CCC")
    axes[0].legend(frameon=False, ncol=3)

    axes[1].set_title("(b) RMSE")
    axes[1].set_ylabel("RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([trait_labels[trait] for trait in traits], rotation=15)

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)
    return output_path


def plot_learning_curves(history_by_trait, output_dir, traits, trait_labels):
    """Plot CatBoost learning curves for each trait."""
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.6))
    axes = axes.flatten()

    for idx, trait in enumerate(traits):
        ax = axes[idx]
        history = history_by_trait[trait]
        train_rmse = history["learn"]
        val_rmse = history["validation"]
        epochs = np.arange(1, len(train_rmse) + 1)

        ax.plot(epochs, train_rmse, label="Train", color="#4C72B0")
        ax.plot(epochs, val_rmse, label="Validation", color="#C44E52")

        best_iteration = history["best_iteration"] + 1
        best_val = history["best_validation_rmse"]
        ax.axvline(best_iteration, linestyle="--", color="black", linewidth=0.9)
        ax.scatter([best_iteration], [best_val], color="black", s=12, zorder=5)

        ax.set_title(f"({chr(97 + idx)}) {trait_labels[trait]}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("RMSE")
        ax.legend(frameon=False, fontsize=6.8)

    axes[-1].axis("off")
    fig.tight_layout(w_pad=0.6, h_pad=0.7)

    plot_path = os.path.join(output_dir, "catboost_learning_curves.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path


def plot_early_stopping_summary(history_by_trait, output_dir, traits, trait_labels):
    """Summarize best iteration and validation RMSE per trait."""
    labels = [trait_labels[trait] for trait in traits]
    best_iterations = [history_by_trait[trait]["best_iteration"] + 1 for trait in traits]
    best_rmse = [history_by_trait[trait]["best_validation_rmse"] for trait in traits]

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    x = np.arange(len(traits))

    axes[0].bar(x, best_iterations, color="#8172B3", edgecolor="black", alpha=0.85)
    axes[0].set_title("(a) Best iteration")
    axes[0].set_ylabel("Iteration")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)

    axes[1].bar(x, best_rmse, color="#55A868", edgecolor="black", alpha=0.85)
    axes[1].set_title("(b) Best validation RMSE")
    axes[1].set_ylabel("Validation RMSE")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15)

    fig.tight_layout()

    plot_path = os.path.join(output_dir, "early_stopping_summary.png")
    save_figure(fig, plot_path)
    plt.close(fig)
    return plot_path

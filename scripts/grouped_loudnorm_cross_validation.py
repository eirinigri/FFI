"""Group-aware cross-validation for the video-disjoint loudness-normalised data."""

from __future__ import annotations

import argparse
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting.paper import save_figure, setup_paper_style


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

TRAIT_ABBREVIATIONS = {
    "openness": "O",
    "conscientiousness": "C",
    "extraversion": "E",
    "agreeableness": "A",
    "neuroticism": "N",
}


def concordance_correlation_coefficient(y_true, y_pred):
    """Compute Lin's concordance correlation coefficient."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    variance_true = np.var(y_true)
    variance_pred = np.var(y_pred)
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    denominator = (
        variance_true
        + variance_pred
        + (mean_true - mean_pred) ** 2
    )
    return float(2.0 * covariance / (denominator + 1e-12))


def load_training_data(features_path, manifest_path):
    """Load the loudness-normalised training features and attach video IDs."""
    features = pd.read_csv(features_path)
    manifest = pd.read_csv(manifest_path)

    required_manifest = {"clip_stem", "video_id", "split"}
    missing_manifest = required_manifest - set(manifest.columns)
    if missing_manifest:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing_manifest)}"
        )

    if features["file"].duplicated().any():
        raise ValueError("Feature table contains duplicate file identifiers.")
    if manifest["clip_stem"].duplicated().any():
        raise ValueError("Split manifest contains duplicate clip identifiers.")

    merged = features.merge(
        manifest.rename(columns={"clip_stem": "file", "split": "manifest_split"}),
        on="file",
        how="left",
        validate="one_to_one",
    )
    if merged["video_id"].isna().any():
        missing = merged.loc[merged["video_id"].isna(), "file"].head().tolist()
        raise ValueError(f"Missing video IDs for feature rows: {missing}")
    if not (merged["split"] == merged["manifest_split"]).all():
        raise ValueError("Feature-table and manifest split labels do not agree.")

    train = merged[merged["split"] == "train"].reset_index(drop=True)
    if len(train) != 6002:
        raise ValueError(f"Expected 6,002 training clips, found {len(train):,}.")

    target_columns = [f"target_{trait}" for trait in TRAITS]
    excluded = {
        "file",
        "split",
        "manifest_split",
        "video_id",
        *target_columns,
    }
    feature_columns = [
        column for column in train.columns if column not in excluded
    ]
    if len(feature_columns) != 88:
        raise ValueError(
            f"Expected 88 acoustic features, found {len(feature_columns)}."
        )

    X = train[feature_columns].to_numpy(dtype=float)
    Y = train[target_columns].to_numpy(dtype=float)
    groups = train["video_id"].astype(str).to_numpy()
    return X, Y, groups


def run_grouped_cross_validation(X, Y, groups, n_splits=5):
    """Train one CatBoost model per trait and group-aware fold."""
    splitter = GroupKFold(n_splits=n_splits)
    rows = []
    fold_rows = []

    for fold, (train_idx, validation_idx) in enumerate(
        splitter.split(X, Y, groups),
        start=1,
    ):
        train_groups = set(groups[train_idx])
        validation_groups = set(groups[validation_idx])
        overlap = train_groups & validation_groups
        if overlap:
            raise RuntimeError(
                f"Fold {fold} has {len(overlap)} overlapping video IDs."
            )

        fold_rows.append(
            {
                "fold": fold,
                "n_train_clips": len(train_idx),
                "n_validation_clips": len(validation_idx),
                "n_train_videos": len(train_groups),
                "n_validation_videos": len(validation_groups),
                "overlapping_video_ids": len(overlap),
            }
        )

        for trait_index, trait in enumerate(TRAITS):
            model = CatBoostRegressor(
                iterations=500,
                learning_rate=0.05,
                depth=6,
                loss_function="RMSE",
                early_stopping_rounds=30,
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(
                Pool(X[train_idx], Y[train_idx, trait_index]),
                eval_set=Pool(
                    X[validation_idx],
                    Y[validation_idx, trait_index],
                ),
                use_best_model=True,
            )
            predictions = model.predict(X[validation_idx])
            truth = Y[validation_idx, trait_index]
            rows.append(
                {
                    "fold": fold,
                    "trait": trait,
                    "trait_label": TRAIT_LABELS[trait],
                    "n_train_clips": len(train_idx),
                    "n_validation_clips": len(validation_idx),
                    "n_train_videos": len(train_groups),
                    "n_validation_videos": len(validation_groups),
                    "overlapping_video_ids": len(overlap),
                    "best_iteration": int(model.get_best_iteration()),
                    "ccc": concordance_correlation_coefficient(
                        truth,
                        predictions,
                    ),
                    "rmse": float(
                        np.sqrt(mean_squared_error(truth, predictions))
                    ),
                    "mae": float(mean_absolute_error(truth, predictions)),
                    "r2": float(r2_score(truth, predictions)),
                }
            )

        print(
            f"Fold {fold}/{n_splits}: "
            f"{len(train_idx):,} train clips, "
            f"{len(validation_idx):,} validation clips, "
            "0 overlapping video IDs"
        )

    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def summarise_results(fold_results):
    """Aggregate fold metrics for thesis reporting."""
    summary = (
        fold_results.groupby(["trait", "trait_label"], sort=False)
        .agg(
            mean_ccc=("ccc", "mean"),
            std_ccc=("ccc", "std"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            mean_best_iteration=("best_iteration", "mean"),
        )
        .reset_index()
    )

    fold_macro = (
        fold_results.groupby("fold")[["ccc", "rmse", "mae", "r2"]]
        .mean()
    )
    macro = {
        "trait": "macro_average",
        "trait_label": "Macro Average",
        "mean_ccc": fold_macro["ccc"].mean(),
        "std_ccc": fold_macro["ccc"].std(),
        "mean_rmse": fold_macro["rmse"].mean(),
        "std_rmse": fold_macro["rmse"].std(),
        "mean_mae": fold_macro["mae"].mean(),
        "std_mae": fold_macro["mae"].std(),
        "mean_r2": fold_macro["r2"].mean(),
        "std_r2": fold_macro["r2"].std(),
        "mean_best_iteration": summary["mean_best_iteration"].mean(),
    }
    return pd.concat([summary, pd.DataFrame([macro])], ignore_index=True)


def plot_results(fold_results, summary, output_path):
    """Create a compact replacement for the old cross-validation figure."""
    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0))
    folds = sorted(fold_results["fold"].unique())

    for trait in TRAITS:
        trait_rows = fold_results[
            fold_results["trait"] == trait
        ].sort_values("fold")
        axes[0].plot(
            folds,
            trait_rows["ccc"],
            marker="o",
            markersize=3,
            label=TRAIT_ABBREVIATIONS[trait],
        )
    axes[0].set_title("(a) CCC by group-aware fold")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("CCC")
    axes[0].set_xticks(folds)
    axes[0].legend(frameon=False, ncol=5, loc="lower center")

    trait_summary = summary[summary["trait"].isin(TRAITS)].set_index(
        "trait"
    ).loc[TRAITS]
    x = np.arange(len(TRAITS))
    axes[1].bar(
        x,
        trait_summary["mean_ccc"],
        yerr=trait_summary["std_ccc"],
        capsize=3,
        color="#4C72B0",
        edgecolor="black",
        linewidth=0.7,
    )
    axes[1].set_title("(b) Mean CCC across folds")
    axes[1].set_ylabel("CCC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(
        [TRAIT_ABBREVIATIONS[trait] for trait in TRAITS]
    )

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run GroupKFold cross-validation on the loudness-normalised "
            "video-disjoint training data."
        )
    )
    parser.add_argument(
        "--features",
        default="data/processed/features_video_disjoint_loudnorm.csv",
    )
    parser.add_argument(
        "--manifest",
        default="data_new/split_manifest.csv",
    )
    parser.add_argument(
        "--results-dir",
        default="results/video_disjoint_split/loudnorm_grouped_cv",
    )
    parser.add_argument(
        "--figure-dir",
        default="figures/video_disjoint_loudnorm_plots",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    figure_dir = Path(args.figure_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    X, Y, groups = load_training_data(args.features, args.manifest)
    print(
        f"Loaded {len(X):,} training clips from "
        f"{len(np.unique(groups)):,} source videos."
    )
    fold_results, fold_manifest = run_grouped_cross_validation(
        X,
        Y,
        groups,
        n_splits=args.n_splits,
    )
    summary = summarise_results(fold_results)

    fold_results.to_csv(results_dir / "grouped_cv_fold_results.csv", index=False)
    fold_manifest.to_csv(results_dir / "grouped_cv_folds.csv", index=False)
    summary.to_csv(results_dir / "grouped_cv_summary.csv", index=False)
    plot_results(
        fold_results,
        summary,
        figure_dir / "grouped_cv_results.png",
    )

    print("\nGroup-aware CV summary:")
    print(
        summary[
            ["trait_label", "mean_ccc", "std_ccc", "mean_rmse", "mean_r2"]
        ].to_string(index=False)
    )
    print(f"\nResults: {results_dir}")
    print(f"Figure: {figure_dir / 'grouped_cv_results.pdf'}")


if __name__ == "__main__":
    main()

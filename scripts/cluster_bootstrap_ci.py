"""Video-cluster bootstrap confidence intervals for the thesis CatBoost models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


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
    """Compute Lin's concordance correlation coefficient."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
    denominator = (
        np.var(y_true)
        + np.var(y_pred)
        + (mean_true - mean_pred) ** 2
    )
    return float(2.0 * covariance / (denominator + 1e-12))


def load_test_data(features_path, manifest_path):
    """Load the video-disjoint test data and attach source video groups."""
    features = pd.read_csv(features_path)
    manifest = pd.read_csv(manifest_path)

    required_feature_columns = {"file", "split"}
    missing_features = required_feature_columns - set(features.columns)
    if missing_features:
        raise ValueError(
            f"Feature table is missing columns: {sorted(missing_features)}"
        )

    required_manifest_columns = {"clip_stem", "video_id", "split"}
    missing_manifest = required_manifest_columns - set(manifest.columns)
    if missing_manifest:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing_manifest)}"
        )

    test = features[features["split"] == "test"].copy()
    test = test.merge(
        manifest.rename(
            columns={
                "clip_stem": "file",
                "split": "manifest_split",
            }
        ),
        on="file",
        how="left",
        validate="one_to_one",
    ).reset_index(drop=True)

    if len(test) != 2000:
        raise ValueError(f"Expected 2,000 test clips, found {len(test):,}.")
    if test["video_id"].isna().any():
        raise ValueError("Some test clips do not have a source video ID.")
    if not (test["manifest_split"] == "test").all():
        raise ValueError("Feature and manifest test assignments do not agree.")

    target_columns = [f"target_{trait}" for trait in TRAITS]
    excluded = {
        "file",
        "split",
        "manifest_split",
        "video_id",
        *target_columns,
    }
    feature_columns = [
        column for column in test.columns if column not in excluded
    ]
    if len(feature_columns) != 88:
        raise ValueError(
            f"Expected 88 acoustic features, found {len(feature_columns)}."
        )

    X_test = test[feature_columns].to_numpy(dtype=float)
    Y_test = test[target_columns].to_numpy(dtype=float)
    groups = test["video_id"].astype(str).to_numpy()
    return X_test, Y_test, groups


def load_predictions(X_test, model_dir):
    """Generate predictions from the saved thesis CatBoost models."""
    predictions = np.zeros((len(X_test), len(TRAITS)), dtype=float)
    for trait_index, trait in enumerate(TRAITS):
        model_path = model_dir / f"catboost_{trait}.cbm"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model: {model_path}")
        model = CatBoostRegressor()
        model.load_model(model_path)
        predictions[:, trait_index] = model.predict(X_test)
    return predictions


def cluster_bootstrap(Y_test, predictions, groups, n_bootstrap, seed):
    """Bootstrap CCC after sampling source-video clusters with replacement."""
    unique_groups, group_codes = np.unique(groups, return_inverse=True)
    member_indices = [
        np.flatnonzero(group_codes == group_index)
        for group_index in range(len(unique_groups))
    ]
    rng = np.random.default_rng(seed)
    trait_samples = np.zeros(
        (n_bootstrap, len(TRAITS)),
        dtype=float,
    )

    for bootstrap_index in range(n_bootstrap):
        sampled_groups = rng.integers(
            0,
            len(unique_groups),
            size=len(unique_groups),
        )
        sample_indices = np.concatenate(
            [member_indices[group_index] for group_index in sampled_groups]
        )
        for trait_index in range(len(TRAITS)):
            trait_samples[bootstrap_index, trait_index] = (
                concordance_correlation_coefficient(
                    Y_test[sample_indices, trait_index],
                    predictions[sample_indices, trait_index],
                )
            )

    point_estimates = np.array(
        [
            concordance_correlation_coefficient(
                Y_test[:, trait_index],
                predictions[:, trait_index],
            )
            for trait_index in range(len(TRAITS))
        ]
    )
    macro_samples = trait_samples.mean(axis=1)

    rows = []
    for trait_index, trait in enumerate(TRAITS):
        rows.append(
            {
                "level": "trait_ci",
                "trait": trait,
                "trait_label": TRAIT_LABELS[trait],
                "model": "CatBoost",
                "metric": "ccc",
                "point_estimate": point_estimates[trait_index],
                "ci_lower_95": np.quantile(
                    trait_samples[:, trait_index],
                    0.025,
                ),
                "ci_upper_95": np.quantile(
                    trait_samples[:, trait_index],
                    0.975,
                ),
                "bootstrap_unit": "video_id",
                "n_bootstrap": n_bootstrap,
                "seed": seed,
                "n_test_clips": len(Y_test),
                "n_test_clusters": len(unique_groups),
            }
        )

    rows.append(
        {
            "level": "macro_ci",
            "trait": "macro_average",
            "trait_label": "Macro Average",
            "model": "CatBoost",
            "metric": "ccc",
            "point_estimate": point_estimates.mean(),
            "ci_lower_95": np.quantile(macro_samples, 0.025),
            "ci_upper_95": np.quantile(macro_samples, 0.975),
            "bootstrap_unit": "video_id",
            "n_bootstrap": n_bootstrap,
            "seed": seed,
            "n_test_clips": len(Y_test),
            "n_test_clusters": len(unique_groups),
        }
    )

    cluster_sizes = np.bincount(group_codes)
    metadata = {
        "bootstrap_method": "percentile cluster bootstrap",
        "bootstrap_unit": "video_id",
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_test_clips": int(len(Y_test)),
        "n_test_clusters": int(len(unique_groups)),
        "cluster_size_min": int(cluster_sizes.min()),
        "cluster_size_median": float(np.median(cluster_sizes)),
        "cluster_size_max": int(cluster_sizes.max()),
        "sampling_description": (
            "Sample source video IDs with replacement and include every "
            "test clip belonging to each sampled video."
        ),
    }
    return pd.DataFrame(rows), metadata


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute video-cluster bootstrap CCC intervals for the saved "
            "thesis CatBoost models."
        )
    )
    parser.add_argument(
        "--features",
        default="data/processed/features.csv",
    )
    parser.add_argument(
        "--manifest",
        default="data_new/split_manifest.csv",
    )
    parser.add_argument(
        "--model-dir",
        default="models/final_catboost",
    )
    parser.add_argument(
        "--output-dir",
        default="results/video_disjoint_split/robustness",
    )
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X_test, Y_test, groups = load_test_data(
        Path(args.features),
        Path(args.manifest),
    )
    predictions = load_predictions(X_test, Path(args.model_dir))
    summary, metadata = cluster_bootstrap(
        Y_test,
        predictions,
        groups,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    summary_path = output_dir / "model_cluster_ci_summary.csv"
    metadata_path = output_dir / "model_cluster_ci_metadata.json"
    summary.to_csv(summary_path, index=False)
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"Loaded {metadata['n_test_clips']:,} test clips from "
        f"{metadata['n_test_clusters']:,} source videos."
    )
    print(
        summary[
            [
                "trait_label",
                "point_estimate",
                "ci_lower_95",
                "ci_upper_95",
            ]
        ].to_string(index=False)
    )
    print(f"\nSummary: {summary_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()

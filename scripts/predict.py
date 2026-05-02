"""
Prediction Script for Personality Recognition
Loads trained CatBoost models and predicts personality traits from audio.
Optionally produces conformal prediction intervals alongside point estimates.
Supports constant-width (Phase 1) and adaptive-width (Phase 2) methods.
"""

import os
import argparse
import sys
from pathlib import Path
import numpy as np
import opensmile
from catboost import CatBoostRegressor
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.uncertainty.conformal import (
    load_conformal_config, predict_constant_interval,
    predict_adaptive_interval, get_catboost_virtual_uncertainty,
    get_residual_model_uncertainty,
)

# Personality traits
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


def extract_features(audio_path, smile):
    """Extract eGeMAPS features from a single audio file."""
    features = smile.process_file(audio_path)
    return features.iloc[0].values


def predict(audio_path, models, smile):
    """Predict personality traits for an audio file."""
    # Extract features
    features = extract_features(audio_path, smile)

    # Predict each trait
    predictions = {}
    for trait in TRAITS:
        model = models[trait]
        pred = model.predict([features])[0]
        predictions[trait] = float(pred)

    return predictions, features


def main():
    parser = argparse.ArgumentParser(description="Predict personality traits from audio")
    parser.add_argument("audio", type=str, help="Path to audio file")
    parser.add_argument("--model_dir", type=str, default="models/final_catboost",
                        help="Directory containing trained models")
    parser.add_argument("--residual_dir", type=str, default="models/residual_models",
                        help="Directory containing residual uncertainty models")
    parser.add_argument("--method", type=str, default="adaptive",
                        choices=["constant", "adaptive"],
                        help="Conformal interval method (default: adaptive)")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Miscoverage rate for conformal intervals "
                             "(default: use value from config)")
    parser.add_argument("--no_intervals", action="store_true",
                        help="Disable conformal prediction intervals")
    args = parser.parse_args()

    # Initialize OpenSMILE
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    # Load models
    print(f"[INFO] Loading models from {args.model_dir}...")
    models = {}
    for trait in TRAITS:
        model_path = os.path.join(args.model_dir, f'catboost_{trait}.cbm')
        model = CatBoostRegressor()
        model.load_model(model_path)
        models[trait] = model

    # Load conformal config(s)
    conformal_config = None
    active_method = None
    if not args.no_intervals:
        # Try adaptive first (preferred), fall back to constant
        if args.method == 'adaptive':
            adaptive_path = os.path.join(args.model_dir,
                                         'adaptive_conformal_config.json')
            if os.path.exists(adaptive_path):
                try:
                    conformal_config = load_conformal_config(adaptive_path)
                    active_method = 'adaptive'
                except Exception as e:
                    print(f"[WARN] Could not load adaptive config: {e}")

        if conformal_config is None:
            constant_path = os.path.join(args.model_dir,
                                         'conformal_config.json')
            if os.path.exists(constant_path):
                try:
                    conformal_config = load_conformal_config(constant_path)
                    active_method = 'constant'
                    if args.method == 'adaptive':
                        print("[WARN] Adaptive config not found — "
                              "falling back to constant intervals")
                except Exception as e:
                    print(f"[WARN] Could not load conformal config: {e}")

        if conformal_config is not None:
            alpha = conformal_config.get('alpha', 0.10)
            if args.alpha is not None and args.alpha != alpha:
                print(f"[WARN] Requested α={args.alpha} but config was "
                      f"calibrated with α={alpha}. Re-calibrate for a "
                      f"different α. Using α={alpha}.")
            print(f"[INFO] Conformal intervals loaded "
                  f"(method={active_method}, α={alpha})")
        else:
            print("[INFO] No conformal config found — "
                  "showing point predictions only")

    # Load residual models for adaptive uncertainty (if needed)
    residual_models = {}
    if active_method == 'adaptive':
        for trait in TRAITS:
            res_path = os.path.join(args.residual_dir, f'residual_{trait}.cbm')
            if os.path.exists(res_path):
                res_model = CatBoostRegressor()
                res_model.load_model(res_path)
                residual_models[trait] = res_model

    # Predict
    print(f"[INFO] Predicting for {args.audio}...")
    predictions, features = predict(args.audio, models, smile)

    # Display results
    coverage_pct = int((1 - conformal_config.get('alpha', 0.10)) * 100) \
        if conformal_config else 90
    print("\n" + "=" * 62)
    print("PERSONALITY PREDICTIONS")
    print("=" * 62)

    if conformal_config is not None:
        alpha = conformal_config.get('alpha', 0.10)
        print(f"Method: {active_method} | α = {alpha}")
        print(f"{'Trait':<20} {'Score':>7}  "
              f"{f'{coverage_pct}% Interval':>20}  {'Width':>7}")
        print("-" * 62)

        for trait, score in predictions.items():
            q_hat = conformal_config['traits'][trait]['q_hat']

            if active_method == 'adaptive':
                # Compute per-sample uncertainty
                feat_2d = features.reshape(1, -1)
                if trait in residual_models:
                    u = get_residual_model_uncertainty(
                        residual_models[trait], feat_2d
                    )
                else:
                    u = get_catboost_virtual_uncertainty(
                        models[trait], feat_2d
                    )
                lower, upper = predict_adaptive_interval(
                    np.array([score]), q_hat, u
                )
            else:
                lower, upper = predict_constant_interval(score, q_hat)

            lo = float(np.asarray(lower).flat[0])
            hi = float(np.asarray(upper).flat[0])
            width = hi - lo
            print(f"{trait.capitalize():<20} {score:>7.3f}  "
                  f"[{lo:.3f}, {hi:.3f}]          {width:>7.3f}")
    else:
        for trait, score in predictions.items():
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            print(f"{trait.capitalize():20} [{bar}] {score:.3f}")


if __name__ == "__main__":
    main()

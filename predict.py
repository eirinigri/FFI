"""
Prediction Script for Personality Recognition
Loads trained CatBoost models and predicts personality traits from audio.
Optionally produces conformal prediction intervals alongside point estimates.
"""

import os
import argparse
import opensmile
from catboost import CatBoostRegressor
from conformal import load_conformal_config, predict_constant_interval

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

    return predictions


def main():
    parser = argparse.ArgumentParser(description="Predict personality traits from audio")
    parser.add_argument("audio", type=str, help="Path to audio file")
    parser.add_argument("--model_dir", type=str, default="models",
                        help="Directory containing trained models")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Miscoverage rate for conformal intervals "
                             "(default: use value from conformal_config.json)")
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

    # Load conformal config (if available)
    conformal_config = None
    if not args.no_intervals:
        config_path = os.path.join(args.model_dir, 'conformal_config.json')
        if os.path.exists(config_path):
            try:
                conformal_config = load_conformal_config(config_path)
                alpha = conformal_config.get('alpha', 0.10)
                if args.alpha is not None and args.alpha != alpha:
                    print(f"[WARN] Requested α={args.alpha} but config was "
                          f"calibrated with α={alpha}. Re-calibrate for a "
                          f"different α. Using α={alpha}.")
                print(f"[INFO] Conformal intervals loaded "
                      f"(method={conformal_config.get('method', 'constant')}, "
                      f"α={alpha})")
            except Exception as e:
                print(f"[WARN] Could not load conformal config: {e}")
                conformal_config = None
        else:
            print("[INFO] No conformal_config.json found — "
                  "showing point predictions only")

    # Predict
    print(f"[INFO] Predicting for {args.audio}...")
    predictions = predict(args.audio, models, smile)

    # Display results
    print("\n" + "=" * 60)
    print("PERSONALITY PREDICTIONS")
    print("=" * 60)

    if conformal_config is not None:
        alpha = conformal_config.get('alpha', 0.10)
        print(f"{'Trait':<20} {'Score':>7}  {'90% Interval':>20}  {'Width':>7}")
        print("-" * 60)
        for trait, score in predictions.items():
            q_hat = conformal_config['traits'][trait]['q_hat']
            lower, upper = predict_constant_interval(score, q_hat)
            lo = float(lower)
            hi = float(upper)
            width = hi - lo
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            print(f"{trait.capitalize():<20} {score:>7.3f}  "
                  f"[{lo:.3f}, {hi:.3f}]          {width:>7.3f}")
    else:
        for trait, score in predictions.items():
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            print(f"{trait.capitalize():20} [{bar}] {score:.3f}")


if __name__ == "__main__":
    main()

"""
Prediction Script for Personality Recognition
Loads trained CatBoost models and predicts personality traits from audio.
"""

import os
import argparse
import opensmile
from catboost import CatBoostRegressor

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
    parser.add_argument("--model_dir", type=str, default="models", help="Directory containing trained models")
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
    
    # Predict
    print(f"[INFO] Predicting for {args.audio}...")
    predictions = predict(args.audio, models, smile)
    
    # Display results
    print("\n" + "=" * 40)
    print("PERSONALITY PREDICTIONS")
    print("=" * 40)
    for trait, score in predictions.items():
        bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
        print(f"{trait.capitalize():20} [{bar}] {score:.3f}")


if __name__ == "__main__":
    main()

"""
Data Inspection and Feature Importance Analysis
Inspects the dataset and identifies most discriminative features per personality trait
"""

import pickle
import pandas as pd
import numpy as np
import os
from tqdm import tqdm

from audio_feature_utils import extract_all_features
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Settings
BASE_DIR = '.'
TRAIN_DIR = os.path.join(BASE_DIR, 'training')
VAL_DIR = os.path.join(BASE_DIR, 'validation')
TEST_DIR = os.path.join(BASE_DIR, 'testing')

N_SAMPLES = 200  # Number of samples for feature analysis

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
TRAIT_NAMES = {
    'openness': 'Openness (O)',
    'conscientiousness': 'Conscientiousness (C)',
    'extraversion': 'Extraversion (E)',
    'agreeableness': 'Agreeableness (A)',
    'neuroticism': 'Neuroticism (N)'
}


def inspect_pickle(filepath, description, is_annotation=False):
    """Inspects a .pkl file and displays information."""
    print("\n" + "=" * 70)
    print(f"{description}")
    print("=" * 70)
    
    if not os.path.exists(filepath):
        print(f"[ERROR] File does not exist: {filepath}")
        return None
    
    try:
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
        except (UnicodeDecodeError, ValueError, ModuleNotFoundError):
            with open(filepath, 'rb') as f:
                data = pickle.load(f, encoding='latin1')
        
        print(f"[OK] File loaded successfully")
        print(f"Type: {type(data).__name__}")
        
        if isinstance(data, dict):
            print(f"Total keys: {len(data)}")
            
            if is_annotation:
                print(f"\nPERSONALITY TRAITS:")
                for key in data.keys():
                    if isinstance(data[key], dict):
                        num_videos = len(data[key])
                        scores = list(data[key].values())
                        if scores:
                            min_score = min(scores)
                            max_score = max(scores)
                            avg_score = sum(scores) / len(scores)
                            print(f"  {key:18s}: {num_videos:4d} videos | Scores: [{min_score:.3f} - {max_score:.3f}] avg={avg_score:.3f}")
            else:
                print(f"\nTRANSCRIPTION SAMPLES:")
                sample_items = list(data.items())[:3]
                for video_name, text in sample_items:
                    text_preview = text[:80] + "..." if len(text) > 80 else text
                    print(f"  {video_name}: {text_preview}")
        
        return data
        
    except Exception as e:
        print(f"[ERROR] Loading file: {e}")
        return None


def count_audio_files(base_dir):
    """Counts WAV audio files in directory structure."""
    audio_count = 0
    for root, dirs, files in os.walk(base_dir):
        audio_files = [f for f in files if f.lower().endswith('.wav')]
        audio_count += len(audio_files)
    return audio_count


def get_audio_path(media_path):
    """Return the WAV path if it exists and is non-empty, otherwise None."""
    try:
        if media_path.lower().endswith('.wav'):
            if os.path.exists(media_path) and os.path.getsize(media_path) > 1000:
                return media_path
        return None
    except:
        return None


def analyze_feature_importance():
    """Analyze which features are most important for each trait."""
    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70)
    print(f"\nAnalyzing {N_SAMPLES} audio clips to identify discriminative features...")
    
    # Load annotations
    train_annotations = inspect_pickle(
        os.path.join(TRAIN_DIR, 'annotation_training.pkl'),
        "Loading training annotations", is_annotation=True)
    
    if train_annotations is None:
        print("[ERROR] Cannot load annotations!")
        return
    
    # Collect audio files (WAV only)
    print(f"\n[INFO] Collecting WAV audio files...")
    audio_files = []
    for root, _, files in os.walk(TRAIN_DIR):
        wav_paths = [os.path.join(root, f) for f in sorted(files)
                     if f.lower().endswith('.wav')]
        audio_files.extend(wav_paths)
        if len(audio_files) >= N_SAMPLES:
            break

    audio_files = audio_files[:N_SAMPLES]
    print(f"[OK] Found {len(audio_files)} WAV files")
    
    # Extract features
    print(f"\n[INFO] Extracting features from audio files...")
    data_samples = []
    
    for media_path in tqdm(audio_files, desc="Processing"):
        # Get base filename (WAV)
        base_name = os.path.basename(media_path)
        
        # Check if annotations exist for this file (consider matching MP4 key)
        candidate_names = [base_name]
        if base_name.lower().endswith('.wav'):
            candidate_names.append(base_name[:-4] + '.mp4')
        elif base_name.lower().endswith('.mp4'):
            candidate_names.append(base_name[:-4] + '.wav')

        annotation_name = None
        for name in candidate_names:
            if all(name in train_annotations[trait] for trait in TRAITS):
                annotation_name = name
                break

        if annotation_name is None:
            continue
        
        audio_path = get_audio_path(media_path)
        if audio_path is None:
            continue
        
        features = extract_all_features(audio_path)
        
        if features is None:
            continue
        
        sample = features.copy()
        for trait in TRAITS:
            sample[f'target_{trait}'] = train_annotations[trait][annotation_name]
        
        data_samples.append(sample)

    
    if len(data_samples) < 20:
        print(f"\n[ERROR] Not enough samples. Only processed {len(data_samples)} audio clips.")
        return
    
    print(f"\n[OK] Successfully processed {len(data_samples)} audio clips")
    
    # Create dataframe
    df = pd.DataFrame(data_samples)
    feature_names = [col for col in df.columns if not col.startswith('target_')]
    
    print(f"[INFO] Using {len(feature_names)} features\n")
    
    # Train models for each trait
    print("=" * 70)
    print("FEATURE IMPORTANCE PER TRAIT")
    print("=" * 70)
    
    for trait in TRAITS:
        print(f"\n{'=' * 70}")
        print(f"{TRAIT_NAMES[trait]}")
        print('=' * 70)
        
        X = df[feature_names].values
        y = df[f'target_{trait}'].values
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        model.fit(X_scaled, y)
        
        y_pred = model.predict(X_scaled)
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)
        
        print(f"\nModel Performance: MAE={mae:.4f} | R²={r2:.4f}")
        
        importances = model.feature_importances_
        feature_importance = list(zip(feature_names, importances))
        sorted_features = sorted(feature_importance, key=lambda x: x[1], reverse=True)
        
        print(f"\nTOP 10 MOST DISCRIMINATIVE FEATURES:")
        print("-" * 70)
        for i, (feat_name, importance) in enumerate(sorted_features[:10], 1):
            bar = "█" * int(importance * 100)
            print(f"{i:2d}. {feat_name:30s} {importance:6.4f} {bar}")


def inspect_dataset():
    """Inspect the dataset structure."""
    print("\n" + "=" * 70)
    print("DATASET INSPECTION")
    print("=" * 70)
    
    # Training data
    train_ann_path = os.path.join(TRAIN_DIR, 'annotation_training.pkl')
    train_trans_path = os.path.join(TRAIN_DIR, 'transcription_training.pkl')
    
    print("\n[TRAINING DATA]")
    inspect_pickle(train_ann_path, "Training Annotations", is_annotation=True)
    inspect_pickle(train_trans_path, "Training Transcriptions", is_annotation=False)
    train_audio = count_audio_files(TRAIN_DIR)
    print(f"\nAudio files found: {train_audio}")
    
    # Validation data
    val_ann_path = os.path.join(VAL_DIR, 'annotation_validation.pkl')
    val_trans_path = os.path.join(VAL_DIR, 'transcription_validation.pkl')
    
    print("\n[VALIDATION DATA]")
    inspect_pickle(val_ann_path, "Validation Annotations", is_annotation=True)
    inspect_pickle(val_trans_path, "Validation Transcriptions", is_annotation=False)
    val_audio = count_audio_files(VAL_DIR)
    print(f"\nAudio files found: {val_audio}")
    
    # Test data
    test_ann_path = os.path.join(TEST_DIR, 'annotation_test.pkl')
    test_trans_path = os.path.join(TEST_DIR, 'transcription_test.pkl')
    
    print("\n[TEST DATA]")
    inspect_pickle(test_ann_path, "Test Annotations", is_annotation=True)
    inspect_pickle(test_trans_path, "Test Transcriptions", is_annotation=False)
    test_audio = count_audio_files(TEST_DIR)
    print(f"\nAudio files found: {test_audio}")
    
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Training audio files:   {train_audio}")
    print(f"Validation audio files: {val_audio}")
    print(f"Test audio files:       {test_audio}")
    print(f"Total audio files:      {train_audio + val_audio + test_audio}")
    print("=" * 70)


def main():
    """Main function."""
    print("=" * 70)
    print("DATA INSPECTION & FEATURE ANALYSIS")
    print("=" * 70)
    print("\n1. Inspecting dataset structure...")
    print("2. Analyzing feature importance per trait...\n")
    
    # Inspect dataset
    inspect_dataset()
    
    # Analyze features
    analyze_feature_importance()
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()



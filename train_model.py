"""
Complete Training and Evaluation Script for Personality Recognition
Trains models for all Big Five traits and evaluates feature importance
"""

import argparse
import pickle
import pandas as pd
import numpy as np
import os
import librosa
import subprocess
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
from scipy.signal import find_peaks

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Settings
TRAIN_DIR = './training'
VAL_DIR = './validation'
TEST_DIR = './testing'

# Audio settings
SAMPLE_RATE = 16000
N_MFCC = 13
MAX_AUDIO_LENGTH = 15
N_SAMPLES_TRAIN = None  # None means use all available training samples
N_SAMPLES_VAL = None    # None means use all available validation samples

# Personality traits  
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
TRAIT_NAMES = {
    'openness': 'Openness (O)',
    'conscientiousness': 'Conscientiousness (C)',
    'extraversion': 'Extraversion (E)',
    'agreeableness': 'Agreeableness (A)',
    'neuroticism': 'Neuroticism (N)'
}


def get_audio_path(media_path, temp_audio_path='temp_audio.wav'):
    """Get audio path - if WAV, return directly; if MP4, extract audio using ffmpeg."""
    try:
        # If it's already a WAV file, return it directly
        if media_path.endswith('.wav'):
            if os.path.exists(media_path) and os.path.getsize(media_path) > 1000:
                return media_path
            return None
        
        # If it's an MP4, extract audio to temp file
        if media_path.endswith('.mp4'):
            if os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
            
            command = [
                'ffmpeg', '-i', media_path, '-vn',
                '-acodec', 'pcm_s16le', '-ar', str(SAMPLE_RATE),
                '-ac', '1', '-y', temp_audio_path
            ]
            
            result = subprocess.run(command, stdout=subprocess.DEVNULL, 
                                   stderr=subprocess.DEVNULL, timeout=30)
            
            if result.returncode == 0 and os.path.exists(temp_audio_path):
                if os.path.getsize(temp_audio_path) > 1000:
                    return temp_audio_path
        
        return None
    except:
        return None


def extract_formants(y, sr, n_formants=4):
    """Extract formant frequencies using LPC."""
    try:
        pre_emphasis = 0.97
        y_emphasized = np.append(y[0], y[1:] - pre_emphasis * y[:-1])
        lpc_order = int(sr / 1000) + 2
        lpc_coeffs = librosa.lpc(y_emphasized, order=lpc_order)
        roots = np.roots(lpc_coeffs)
        roots = roots[np.imag(roots) >= 0]
        angles = np.arctan2(np.imag(roots), np.real(roots))
        frequencies = angles * (sr / (2 * np.pi))
        frequencies = sorted([f for f in frequencies if 0 < f < sr/2])
        formants = [f for f in frequencies[:n_formants] if f > 90]
        while len(formants) < n_formants:
            formants.append(0.0)
        return formants[:n_formants]
    except:
        return [0.0] * n_formants


def extract_all_features(audio_path):
    """Extract comprehensive audio features (53 features total)."""
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=MAX_AUDIO_LENGTH)
        if len(y) < SAMPLE_RATE:
            return None
        
        features = {}
        
        # 1. MFCCs (26 features)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        for i in range(N_MFCC):
            features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
            features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])
        
        # 2. Pitch features (5 features)
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = [pitches[magnitudes[:, t].argmax(), t] 
                       for t in range(pitches.shape[1]) 
                       if pitches[magnitudes[:, t].argmax(), t] > 0]
        
        if len(pitch_values) > 0:
            features['pitch_mean'] = np.mean(pitch_values)
            features['pitch_std'] = np.std(pitch_values)
            features['pitch_min'] = np.min(pitch_values)
            features['pitch_max'] = np.max(pitch_values)
            features['pitch_range'] = np.max(pitch_values) - np.min(pitch_values)
        else:
            for k in ['pitch_mean', 'pitch_std', 'pitch_min', 'pitch_max', 'pitch_range']:
                features[k] = 0.0
        
        # 3. Energy features (3 features)
        rms = librosa.feature.rms(y=y)[0]
        features['energy_mean'] = np.mean(rms)
        features['energy_std'] = np.std(rms)
        features['energy_max'] = np.max(rms)
        
        # 4. Zero Crossing Rate (2 features)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # 5. Spectral features (5 features)
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        
        # 6. Tempo (1 feature)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features['tempo'] = tempo
        
        # 7. Chroma features (2 features)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features['chroma_mean'] = np.mean(chroma)
        features['chroma_std'] = np.std(chroma)
        
        # 8. Spectral contrast (2 features)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features['spectral_contrast_mean'] = np.mean(contrast)
        features['spectral_contrast_std'] = np.std(contrast)
        
        # 9. Formant frequencies (8 features)
        frame_length = int(0.025 * sr)
        hop_length = int(0.010 * sr)
        formant_values = {f'f{i+1}': [] for i in range(4)}
        
        for i in range(0, len(y) - frame_length, hop_length):
            frame = y[i:i + frame_length]
            if len(frame) == frame_length:
                formants = extract_formants(frame, sr, n_formants=4)
                for j, f_val in enumerate(formants):
                    if f_val > 0:
                        formant_values[f'f{j+1}'].append(f_val)
        
        for i in range(4):
            formant_key = f'f{i+1}'
            if len(formant_values[formant_key]) > 0:
                features[f'formant_F{i+1}_mean'] = np.mean(formant_values[formant_key])
                features[f'formant_F{i+1}_std'] = np.std(formant_values[formant_key])
            else:
                features[f'formant_F{i+1}_mean'] = 0.0
                features[f'formant_F{i+1}_std'] = 0.0
        
        return features
    except Exception as e:
        return None


def load_annotations(filepath):
    """Load annotation file."""
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f, encoding='latin1')
    except Exception as e:
        print(f"[ERROR] Loading {filepath}: {e}")
        return None


def collect_audio_files(base_dir, max_files=None):
    """Collect all audio file paths (WAV or MP4) from a base directory."""
    audio_files = []
    supported_ext = ('.wav', '.mp4')

    for root, _, files in os.walk(base_dir):
        for filename in sorted(files):
            if not filename.lower().endswith(supported_ext):
                continue

            file_path = os.path.join(root, filename)
            audio_files.append(file_path)

            if max_files and len(audio_files) >= max_files:
                return audio_files[:max_files]

    return audio_files


def extract_features_from_audio(audio_files, annotations, desc="Processing"):
    """Extract features from audio file list."""
    data_samples = []
    
    for media_path in tqdm(audio_files, desc=desc):
        # Get base filename (works for both .wav and .mp4)
        base_name = os.path.basename(media_path)
        # Try both extensions for annotation lookup
        wav_name = base_name.replace('.mp4', '.wav') if base_name.endswith('.mp4') else base_name
        mp4_name = base_name.replace('.wav', '.mp4') if base_name.endswith('.wav') else base_name
        
        # Check if annotations exist for this file
        has_all_traits = False
        annotation_name = None
        for name in [base_name, wav_name, mp4_name]:
            if all(name in annotations[trait] for trait in TRAITS):
                has_all_traits = True
                annotation_name = name
                break
        
        if not has_all_traits:
            continue
        
        # Get audio path (direct for WAV, extracted for MP4)
        audio_path = get_audio_path(media_path)
        if audio_path is None:
            continue
        
        # Extract features
        features = extract_all_features(audio_path)
        
        # Clean up temp file if we extracted from MP4
        is_temp_file = audio_path != media_path
        if features is None:
            if is_temp_file:
                try:
                    os.remove(audio_path)
                except:
                    pass
            continue
        
        # Add target values
        sample = features.copy()
        for trait in TRAITS:
            sample[f'target_{trait}'] = annotations[trait][annotation_name]
        
        data_samples.append(sample)
        
        # Clean up temp file if we extracted from MP4
        if is_temp_file:
            try:
                os.remove(audio_path)
            except:
                pass
    
    return pd.DataFrame(data_samples)


def train_and_evaluate_models(df_train, df_val, feature_names):
    """Train models for each trait and evaluate."""
    print("\n" + "=" * 70)
    print("TRAINING AND EVALUATION")
    print("=" * 70)
    
    results = {}
    models = {}
    scalers = {}
    feature_importance = {}
    
    for trait in TRAITS:
        print(f"\n{'=' * 70}")
        print(f"[INFO] Training: {TRAIT_NAMES[trait]}")
        print('=' * 70)
        
        # Prepare data
        X_train = df_train[feature_names].values
        y_train = df_train[f'target_{trait}'].values
        X_val = df_val[feature_names].values
        y_val = df_val[f'target_{trait}'].values
        
        # Normalize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Train model
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train_scaled)
        y_val_pred = model.predict(X_val_scaled)
        
        # Metrics
        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
        train_r2 = r2_score(y_train, y_train_pred)
        
        val_mae = mean_absolute_error(y_val, y_val_pred)
        val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        val_r2 = r2_score(y_val, y_val_pred)
        
        # Store results
        results[trait] = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'train_r2': train_r2,
            'val_mae': val_mae,
            'val_rmse': val_rmse,
            'val_r2': val_r2
        }
        models[trait] = model
        scalers[trait] = scaler
        
        # Feature importance
        importances = model.feature_importances_
        feature_importance[trait] = list(zip(feature_names, importances))
        
        # Print results
        print(f"\nTraining Performance:")
        print(f"  MAE: {train_mae:.4f}  |  RMSE: {train_rmse:.4f}  |  R²: {train_r2:.4f}")
        print(f"\nValidation Performance:")
        print(f"  MAE: {val_mae:.4f}  |  RMSE: {val_rmse:.4f}  |  R²: {val_r2:.4f}")
        
        # Top features
        sorted_features = sorted(feature_importance[trait], key=lambda x: x[1], reverse=True)
        print(f"\n TOP 10 FEATURES FOR {TRAIT_NAMES[trait]}:")
        print("-" * 70)
        for i, (feat_name, importance) in enumerate(sorted_features[:10], 1):
            bar = "█" * int(importance * 100)
            print(f"{i:2d}. {feat_name:30s} {importance:6.4f} {bar}")
    
    return models, scalers, results, feature_importance


def evaluate_on_test_set(models, scalers, feature_names):
    """Run a one-time evaluation on the held-out test split."""
    print("\n" + "=" * 70)
    print("FINAL TEST EVALUATION")
    print("=" * 70)

    test_annotations = load_annotations(os.path.join(TEST_DIR, 'annotation_test.pkl'))
    if test_annotations is None:
        print("[ERROR] Could not load test annotations. Skipping test evaluation.")
        return

    test_audio = collect_audio_files(TEST_DIR)
    if not test_audio:
        print("[ERROR] No audio files found in test directory. Skipping test evaluation.")
        return

    df_test = extract_features_from_audio(test_audio, test_annotations, "Test")
    if df_test.empty:
        print("[ERROR] Failed to extract any test samples. Skipping test evaluation.")
        return

    print(f"[OK] Prepared {len(df_test)} test samples\n")

    for trait in TRAITS:
        print(f"{'-' * 70}")
        print(f"[INFO] Evaluating on test set: {TRAIT_NAMES[trait]}")
        model = models[trait]
        scaler = scalers[trait]

        X_test = df_test[feature_names].values
        y_test = df_test[f'target_{trait}'].values
        X_test_scaled = scaler.transform(X_test)

        y_pred = model.predict(X_test_scaled)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"  Test MAE : {mae:.4f}")
        print(f"  Test RMSE: {rmse:.4f}")
        print(f"  Test R²  : {r2:.4f}\n")



def print_summary(results):
    """Print summary of all models."""
    print("\n\n" + "=" * 70)
    print("FINAL SUMMARY - ALL TRAITS")
    print("=" * 70)
    
    print("\n{:<20s} {:>10s} {:>10s} {:>10s}".format(
        "Trait", "Val MAE", "Val RMSE", "Val R²"))
    print("-" * 70)
    
    for trait in TRAITS:
        r = results[trait]
        print("{:<20s} {:>10.4f} {:>10.4f} {:>10.4f}".format(
            TRAIT_NAMES[trait], r['val_mae'], r['val_rmse'], r['val_r2']))
    
    print("\n" + "=" * 70)
    print("INTERPRETATION GUIDE:")
    print("=" * 70)
    print("  MAE (Mean Absolute Error): Average prediction error (lower is better)")
    print("  RMSE (Root Mean Squared Error): Penalizes large errors (lower is better)")
    print("  R² (R-squared): Proportion of variance explained (higher is better, max=1.0)")
    print("\nTYPICAL GOOD PERFORMANCE:")
    print("  MAE < 0.12  |  RMSE < 0.15  |  R² > 0.30")


def save_models(models, scalers, save_dir='models'):
    """Save trained models and scalers."""
    os.makedirs(save_dir, exist_ok=True)
    
    for trait in TRAITS:
        model_path = os.path.join(save_dir, f'model_{trait}.pkl')
        scaler_path = os.path.join(save_dir, f'scaler_{trait}.pkl')
        joblib.dump(models[trait], model_path)
        joblib.dump(scalers[trait], scaler_path)
    
    print(f"\n[OK] Models saved to '{save_dir}/' directory")


def main(evaluate_test=False):
    """Main training pipeline."""
    print("=" * 70)
    print("PERSONALITY RECOGNITION MODEL TRAINING")
    print("=" * 70)
    train_limit_display = N_SAMPLES_TRAIN if N_SAMPLES_TRAIN is not None else "All available"
    val_limit_display = N_SAMPLES_VAL if N_SAMPLES_VAL is not None else "All available"
    print(f"\nTraining sample limit: {train_limit_display}")
    print(f"Validation sample limit: {val_limit_display}")
    print(f"Total features: 53")
    print(f"Traits: {len(TRAITS)}\n")
    
    # Load annotations
    print("[INFO] Loading annotations...")
    train_annotations = load_annotations(os.path.join(TRAIN_DIR, 'annotation_training.pkl'))
    val_annotations = load_annotations(os.path.join(VAL_DIR, 'annotation_validation.pkl'))
    
    if train_annotations is None or val_annotations is None:
        print("[ERROR] Failed to load annotations!")
        return
    
    print("[OK] Annotations loaded\n")
    
    # Collect audio files
    print(f"[INFO] Collecting training audio files (limit: {train_limit_display})...")
    train_audio = collect_audio_files(TRAIN_DIR, max_files=N_SAMPLES_TRAIN)
    print(f"[INFO] Collecting validation audio files (limit: {val_limit_display})...")
    val_audio = collect_audio_files(VAL_DIR, max_files=N_SAMPLES_VAL)
    print(f"[OK] Found {len(train_audio)} training audio files")
    print(f"[OK] Found {len(val_audio)} validation audio files\n")
    
    # Extract features
    print("[INFO] Extracting features from training audio files...")
    df_train = extract_features_from_audio(train_audio, train_annotations, "Training")
    print(f"[OK] Processed {len(df_train)} training samples\n")
    
    print("[INFO] Extracting features from validation audio files...")
    df_val = extract_features_from_audio(val_audio, val_annotations, "Validation")
    print(f"[OK] Processed {len(df_val)} validation samples\n")
    
    if len(df_train) < 50 or len(df_val) < 20:
        print("[ERROR] Not enough samples for training!")
        return
    
    # Get feature names
    feature_names = [col for col in df_train.columns if not col.startswith('target_')]
    print(f"[INFO] Using {len(feature_names)} features")
    
    # Train models
    models, scalers, results, feature_importance = train_and_evaluate_models(
        df_train, df_val, feature_names)
    
    # Print summary
    print_summary(results)
    
    # Save models
    save_models(models, scalers)

    # Optional final evaluation on held-out test set
    if evaluate_test:
        evaluate_on_test_set(models, scalers, feature_names)
    
    print("\n" + "=" * 70)
    print("[SUCCESS] TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train personality recognition models")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="After training, run a single evaluation on the held-out test split"
    )
    args = parser.parse_args()

    main(evaluate_test=args.evaluate_test)


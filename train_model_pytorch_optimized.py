"""
Optimized PyTorch Training Script with Feature Caching and CPU Acceleration
Trains neural networks for personality prediction with significant speed improvements
"""

import argparse
import pickle
import pandas as pd
import numpy as np
import os
<<<<<<< Updated upstream
=======
import librosa
from audio_features import extract_all_features
>>>>>>> Stashed changes
import subprocess
import hashlib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
import time
import joblib
from train_utils import train_pytorch_model, evaluate_model

# Advanced stats + Praat

import torch
import torch.nn as nn
import torch.optim as optim
from models import OptimizedPersonalityNet
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from audio_feature_utils import (
    MAX_AUDIO_LENGTH,
    N_MFCC,
    SAMPLE_RATE,
    extract_all_features,
    extract_formants,
)

# Settings
TRAIN_DIR = './training'
VAL_DIR = './validation'
TEST_DIR = './testing'
CACHE_DIR = './feature_cache'

# Audio settings
<<<<<<< Updated upstream
=======
SAMPLE_RATE = 16000
N_MFCC = 16
MAX_AUDIO_LENGTH = 15
>>>>>>> Stashed changes
N_SAMPLES_TRAIN = None
N_SAMPLES_VAL = None

# Frame/functional settings
FRAME_LENGTH = 0.025  # 25 ms
HOP_LENGTH   = 0.010  # 10 ms
N_DCT        = 10     # number of DCT coeffs per contour
N_FORMANTS   = 5      # F1–F5

# PyTorch settings
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 100
PATIENCE = 15  # Early stopping patience

# Device optimization
def get_optimal_device():
    """Get the best available device with optimizations."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"[INFO] Using CUDA GPU: {torch.cuda.get_device_name()}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("[INFO] Using Apple Metal Performance Shaders (MPS)")
    else:
        device = torch.device('cpu')
        # CPU optimizations
        torch.set_num_threads(min(8, torch.get_num_threads()))
        if hasattr(torch.backends, 'mkl'):
            torch.backends.mkl.enabled = True
        print(f"[INFO] Using optimized CPU with {torch.get_num_threads()} threads")
    
    return device

DEVICE = get_optimal_device()

# Personality traits
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
TRAIT_NAMES = {
    'openness': 'Openness (O)',
    'conscientiousness': 'Conscientiousness (C)',
    'extraversion': 'Extraversion (E)',
    'agreeableness': 'Agreeableness (A)',
    'neuroticism': 'Neuroticism (N)'
}




def get_file_hash(filepath):
    """Generate MD5 hash of a file for caching."""
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except:
        return None


def get_audio_path(media_path, temp_audio_path='temp_audio.wav'):
    """Get audio path - if WAV, return directly; if MP4, extract audio."""
    try:
        if media_path.endswith('.wav'):
            if os.path.exists(media_path) and os.path.getsize(media_path) > 1000:
                return media_path
            return None
        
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


<<<<<<< Updated upstream
def extract_all_features(audio_path):
    """Wrapper to preserve existing signature while using shared utilities."""

    return extract_all_features(
        audio_path,
        sample_rate=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        max_audio_length=MAX_AUDIO_LENGTH,
        formant_extractor=extract_formants,
        on_error=lambda exc: None,
    )
=======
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


>>>>>>> Stashed changes


def load_annotations(filepath):
    """Load annotation file."""
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f, encoding='latin1')
    except Exception as e:
        print(f"[ERROR] Loading {filepath}: {e}")
        return None


def collect_audio_files(base_dir, max_files=None):
    """Collect all audio file paths."""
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


def extract_features_with_cache(audio_files, annotations, desc="Processing", cache_name="default"):
    """Extract features with intelligent caching."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f'{cache_name}_features.pkl')
    
    # Try to load from cache
    cached_features = {}
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                cached_features = pickle.load(f)
            print(f"[INFO] Loaded {len(cached_features)} cached features")
        except:
            print("[WARNING] Cache file corrupted, regenerating...")
    
    data_samples = []
    new_features = {}
    cache_hits = 0
    
    for media_path in tqdm(audio_files, desc=desc):
        # Check cache first
        file_hash = get_file_hash(media_path)
        if file_hash and file_hash in cached_features:
            features = cached_features[file_hash]
            cache_hits += 1
        else:
            # Get base filename for annotation lookup
            base_name = os.path.basename(media_path)
            wav_name = base_name.replace('.mp4', '.wav') if base_name.endswith('.mp4') else base_name
            mp4_name = base_name.replace('.wav', '.mp4') if base_name.endswith('.wav') else base_name
            
            # Check if annotations exist
            has_all_traits = False
            annotation_name = None
            for name in [base_name, wav_name, mp4_name]:
                if all(name in annotations[trait] for trait in TRAITS):
                    has_all_traits = True
                    annotation_name = name
                    break
            
            if not has_all_traits:
                continue
            
            # Extract audio and features
            audio_path = get_audio_path(media_path)
            if audio_path is None:
                continue
            
            features = extract_all_features(audio_path)
            
            # Clean up temp file
            is_temp_file = audio_path != media_path
            if is_temp_file:
                try:
                    os.remove(audio_path)
                except:
                    pass
            
            if features is None:
                continue
            
            # Cache the features
            if file_hash:
                new_features[file_hash] = features
        
        # Get annotation name
        base_name = os.path.basename(media_path)
        wav_name = base_name.replace('.mp4', '.wav') if base_name.endswith('.mp4') else base_name
        mp4_name = base_name.replace('.wav', '.mp4') if base_name.endswith('.wav') else base_name
        
        annotation_name = None
        for name in [base_name, wav_name, mp4_name]:
            if all(name in annotations[trait] for trait in TRAITS):
                annotation_name = name
                break
        
        if annotation_name is None:
            continue
        
        # Add target values
        sample = features.copy()
        for trait in TRAITS:
            sample[f'target_{trait}'] = annotations[trait][annotation_name]
        
        data_samples.append(sample)
    
    # Update cache
    if new_features:
        cached_features.update(new_features)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cached_features, f)
            print(f"[INFO] Cached {len(new_features)} new features, {cache_hits} cache hits")
        except:
            print("[WARNING] Could not save cache")
    else:
        print(f"[INFO] {cache_hits} cache hits, 0 new extractions")
    
    return pd.DataFrame(data_samples)

def train_and_evaluate_models(df_train, df_val, feature_names):
    """Train PyTorch models for each trait."""
    print("\n" + "=" * 70)
    print("PYTORCH TRAINING AND EVALUATION")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Max epochs: {EPOCHS}")
    print(f"Early stopping patience: {PATIENCE}")
    
    results = {}
    models = {}
    scalers = {}
    
    for trait in TRAITS:
        print(f"\n{'=' * 70}")
        print(f"[INFO] Training: {TRAIT_NAMES[trait]}")
        print('=' * 70)
        
        start_time = time.time()
        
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
        model, train_losses, val_losses = train_pytorch_model(
            X_train_scaled, y_train, X_val_scaled, y_val, TRAIT_NAMES[trait],
            DEVICE, BATCH_SIZE, EPOCHS, PATIENCE)
        
        # Evaluate
        train_pred, train_mae, train_rmse, train_r2 = evaluate_model(model, X_train_scaled, y_train, DEVICE)
        val_pred, val_mae, val_rmse, val_r2 = evaluate_model(model, X_val_scaled, y_val, DEVICE)
        
        # Store results
        results[trait] = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'train_r2': train_r2,
            'val_mae': val_mae,
            'val_rmse': val_rmse,
            'val_r2': val_r2,
            'training_time': time.time() - start_time
        }
        models[trait] = model
        scalers[trait] = scaler
        
        # Print results
        print(f"\nTraining Performance:")
        print(f"  MAE: {train_mae:.4f}  |  RMSE: {train_rmse:.4f}  |  R²: {train_r2:.4f}")
        print(f"\nValidation Performance:")
        print(f"  MAE: {val_mae:.4f}  |  RMSE: {val_rmse:.4f}  |  R²: {val_r2:.4f}")
        print(f"\nTraining time: {results[trait]['training_time']:.1f} seconds")
    
    return models, scalers, results


def save_pytorch_models(models, scalers, save_dir='models_pytorch'):
    """Save trained PyTorch models and scalers."""
    os.makedirs(save_dir, exist_ok=True)
    
    for trait in TRAITS:
        # Save model
        model_path = os.path.join(save_dir, f'model_{trait}.pth')
        torch.save({
            'model_state_dict': models[trait].state_dict(),
            'input_size': getattr(models[trait], 'input_size', None),
            'hidden_sizes': [128, 64, 32],
            'dropout': 0.3,
            'device': str(DEVICE)
        }, model_path)
        
        # Save scaler
        scaler_path = os.path.join(save_dir, f'scaler_{trait}.pkl')
        joblib.dump(scalers[trait], scaler_path)
    
    print(f"\n[OK] PyTorch models saved to '{save_dir}/' directory")


def evaluate_test_set(models, scalers, feature_names, use_cache=True):
    """Evaluate trained models on the test set."""
    print("\n" + "=" * 70)
    print("PYTORCH TEST SET EVALUATION")
    print("=" * 70)
    
    # Load test annotations
    print("[INFO] Loading test annotations...")
    test_annotations = load_annotations(os.path.join(TEST_DIR, 'annotation_test.pkl'))
    
    if test_annotations is None:
        print("[ERROR] Failed to load test annotations!")
        return None
    
    print("[OK] Test annotations loaded\n")
    
    # Collect test audio files
    print("[INFO] Collecting test audio files...")
    test_audio = collect_audio_files(TEST_DIR)
    print(f"[OK] Found {len(test_audio)} test audio files\n")
    
    # Extract features from test set
    if use_cache:
        print("[INFO] Extracting/loading features from test audio files...")
        df_test = extract_features_with_cache(test_audio, test_annotations, "Testing", "test")
    else:
        print("[INFO] Extracting features from test audio files...")
        df_test = extract_features_from_audio(test_audio, test_annotations, "Testing")
    
    print(f"[OK] Processed {len(df_test)} test samples\n")
    
    if len(df_test) < 10:
        print("[ERROR] Not enough test samples for evaluation!")
        return None
    
    print("=" * 70)
    print("TEST SET PERFORMANCE")
    print("=" * 70)
    
    test_results = {}
    
    for trait in TRAITS:
        print(f"\n[INFO] Evaluating: {TRAIT_NAMES[trait]}")
        print("-" * 50)
        
        # Prepare test data
        X_test = df_test[feature_names].values
        y_test = df_test[f'target_{trait}'].values
        
        # Load trained model and scaler
        model = models[trait]
        scaler = scalers[trait]
        
        # Scale test features
        X_test_scaled = scaler.transform(X_test)
        
        # Get predictions and metrics
        test_pred, test_mae, test_rmse, test_r2 = evaluate_model(model, X_test_scaled, y_test, DEVICE)
        
        # Store results
        test_results[trait] = {
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'test_r2': test_r2,
            'predictions': test_pred,
            'actual': y_test
        }
        
        print(f"Test Performance:")
        print(f"  MAE: {test_mae:.4f}  |  RMSE: {test_rmse:.4f}  |  R²: {test_r2:.4f}")
    
    # Print test summary
    print("\n\n" + "=" * 70)
    print("FINAL TEST SUMMARY - ALL TRAITS (PYTORCH)")
    print("=" * 70)
    
    print("\n{:<20s} {:>10s} {:>10s} {:>10s}".format(
        "Trait", "Test MAE", "Test RMSE", "Test R²"))
    print("-" * 70)
    
    for trait in TRAITS:
        r = test_results[trait]
        print("{:<20s} {:>10.4f} {:>10.4f} {:>10.4f}".format(
            TRAIT_NAMES[trait], r['test_mae'], r['test_rmse'], r['test_r2']))
    
    print("\n" + "=" * 70)
    print("TEST EVALUATION INSIGHTS:")
    print("=" * 70)
    print("  • Test set provides unbiased performance estimates")
    print("  • R² values indicate explained variance in personality traits")
    print("  • Lower MAE/RMSE values indicate better prediction accuracy")
    print("  • Compare with validation performance to check generalization")
    
    return test_results


def extract_features_from_audio(audio_files, annotations, desc="Processing"):
    """Extract features from audio file list without caching (for compatibility)."""
    data_samples = []
    
    for media_path in tqdm(audio_files, desc=desc):
        # Get base filename for annotation lookup
        base_name = os.path.basename(media_path)
        wav_name = base_name.replace('.mp4', '.wav') if base_name.endswith('.mp4') else base_name
        mp4_name = base_name.replace('.wav', '.mp4') if base_name.endswith('.wav') else base_name
        
        # Check if annotations exist
        has_all_traits = False
        annotation_name = None
        for name in [base_name, wav_name, mp4_name]:
            if all(name in annotations[trait] for trait in TRAITS):
                has_all_traits = True
                annotation_name = name
                break
        
        if not has_all_traits:
            continue
        
        # Extract audio and features
        audio_path = get_audio_path(media_path)
        if audio_path is None:
            continue
        
        features = extract_all_features(audio_path)
        
        # Clean up temp file
        is_temp_file = audio_path != media_path
        if is_temp_file:
            try:
                os.remove(audio_path)
            except:
                pass
        
        if features is None:
            continue
        
        # Add target values
        sample = features.copy()
        for trait in TRAITS:
            sample[f'target_{trait}'] = annotations[trait][annotation_name]
        
        data_samples.append(sample)
    
    return pd.DataFrame(data_samples)


def print_summary(results):
    """Print summary of all models."""
    print("\n\n" + "=" * 70)
    print("FINAL SUMMARY - ALL TRAITS (PYTORCH)")
    print("=" * 70)
    
    print("\n{:<20s} {:>10s} {:>10s} {:>10s} {:>12s}".format(
        "Trait", "Val MAE", "Val RMSE", "Val R²", "Time (s)"))
    print("-" * 70)
    
    total_time = 0
    for trait in TRAITS:
        r = results[trait]
        total_time += r['training_time']
        print("{:<20s} {:>10.4f} {:>10.4f} {:>10.4f} {:>12.1f}".format(
            TRAIT_NAMES[trait], r['val_mae'], r['val_rmse'], r['val_r2'], r['training_time']))
    
    print("-" * 70)
    print(f"Total training time: {total_time:.1f} seconds")
    print(f"Device used: {DEVICE}")
    
    print("\n" + "=" * 70)


def main(use_cache=True, evaluate_test=False):
    """Main training pipeline."""
    print("=" * 70)
    print("OPTIMIZED PYTORCH PERSONALITY RECOGNITION TRAINING")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Feature caching: {'Enabled' if use_cache else 'Disabled'}")
    print(f"Feature extraction: Advanced LLD + Functionals")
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
    print(f"[INFO] Collecting audio files...")
    train_audio = collect_audio_files(TRAIN_DIR, max_files=N_SAMPLES_TRAIN)
    val_audio = collect_audio_files(VAL_DIR, max_files=N_SAMPLES_VAL)
    print(f"[OK] Found {len(train_audio)} training audio files")
    print(f"[OK] Found {len(val_audio)} validation audio files\n")
    
    # Extract features with caching
    if use_cache:
        print("[INFO] Extracting features with caching...")
        df_train = extract_features_with_cache(train_audio, train_annotations, "Training", "train")
        df_val = extract_features_with_cache(val_audio, val_annotations, "Validation", "val")
    else:
        print("[INFO] Extracting features without caching...")
        df_train = extract_features_from_audio(train_audio, train_annotations, "Training")
        df_val = extract_features_from_audio(val_audio, val_annotations, "Validation")
    
    print(f"[OK] Processed {len(df_train)} training samples")
    print(f"[OK] Processed {len(df_val)} validation samples\n")
    
    if len(df_train) < 50 or len(df_val) < 20:
        print("[ERROR] Not enough samples for training!")
        return
    
    # Get feature names
    feature_names = [col for col in df_train.columns if not col.startswith('target_')]
    print(f"[INFO] Using {len(feature_names)} features")
    print(f"\n[INFO] Feature list:")
    for i, feat in enumerate(feature_names, 1):
        print(f"  {i:4d}. {feat}")
    
    # Train models
    models, scalers, results = train_and_evaluate_models(df_train, df_val, feature_names)
    
    # Print summary
    print_summary(results)
    
    # Save models
    save_pytorch_models(models, scalers)
    
    # Evaluate on test set if required
    if evaluate_test:
        evaluate_test_set(models, scalers, feature_names, use_cache)
    
    print("\n" + "=" * 70)
    print("[SUCCESS] PYTORCH TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train optimized PyTorch personality recognition models")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable feature caching (slower but uses less disk space)"
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="After training, run evaluation on test split"
    )
    
    args = parser.parse_args()
    main(use_cache=not args.no_cache, evaluate_test=args.evaluate_test)

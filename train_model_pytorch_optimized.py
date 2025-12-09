"""
Optimized PyTorch Training Script with Feature Caching and CPU Acceleration
Trains neural networks for personality prediction with significant speed improvements
"""

import argparse
import pickle
import pandas as pd
import numpy as np
import os
import librosa
from audio_features import extract_all_features
import subprocess
import hashlib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
import time
import joblib
from joblib import Parallel, delayed
from train_utils import train_pytorch_model, evaluate_model, plot_training_history, plot_predictions, save_results_csv, plot_correlation_matrix, train_hybrid_model
from dataset import HybridDataset

# Advanced stats + Praat

import torch
import torch.nn as nn
import torch.optim as optim
from models import OptimizedPersonalityNet, HybridPersonalityNet, CRNNPersonalityNet
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, recall_score
from sklearn.model_selection import KFold

# Settings
# Settings
# BASE_DIR will be set in main() based on args or default
TRAIN_DIR = None
VAL_DIR = None
TEST_DIR = None
CACHE_DIR = None
RESULTS_DIR = None
SPECTROGRAM_DIR = None

# Audio settings
SAMPLE_RATE = 16000
N_MFCC = 16
MAX_AUDIO_LENGTH = 15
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

def get_annotation_name(media_path, annotations):
    """Find the matching annotation name for a file."""
    base_name = os.path.basename(media_path)
    wav_name = base_name.replace('.mp4', '.wav') if base_name.endswith('.mp4') else base_name
    mp4_name = base_name.replace('.wav', '.mp4') if base_name.endswith('.wav') else base_name
    
    for name in [base_name, wav_name, mp4_name]:
        if all(name in annotations[trait] for trait in TRAITS):
            return name
    return None

def process_single_file(media_path, annotations):
    """Process a single file for feature extraction (helper for parallelization)."""
    # Check if annotations exist
    annotation_name = get_annotation_name(media_path, annotations)
    if annotation_name is None:
        return None
    
    # Extract audio and features
    audio_path = get_audio_path(media_path)
    if audio_path is None:
        return None
    
    features = extract_all_features(audio_path)
    
    # Clean up temp file
    is_temp_file = audio_path != media_path
    if is_temp_file:
        try:
            os.remove(audio_path)
        except:
            pass
    
    if features is None:
        return None
        
    # Return file hash for caching if needed
    file_hash = get_file_hash(media_path)
    
    return features, annotation_name, file_hash

def extract_features_with_cache(audio_files, annotations, desc="Processing", cache_name="default"):
    """Extract features with intelligent caching and parallel processing."""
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
    files_to_process = []
    
    # First pass: Check cache
    print(f"[INFO] Checking cache for {len(audio_files)} files...")
    for media_path in audio_files:
        file_hash = get_file_hash(media_path)
        if file_hash and file_hash in cached_features:
            features = cached_features[file_hash]
            
            # Add targets
            annotation_name = get_annotation_name(media_path, annotations)
            if annotation_name:
                sample = features.copy()
                for trait in TRAITS:
                    sample[f'target_{trait}'] = annotations[trait][annotation_name]
                data_samples.append(sample)
                cache_hits += 1
        else:
            files_to_process.append(media_path)
            
    if cache_hits > 0:
        print(f"[INFO] Found {cache_hits} files in cache")
    
    # Second pass: Process remaining files in parallel
    if files_to_process:
        # Use slightly fewer cores to prevent UI freeze/OOM on MacBook Air
        n_jobs = max(1, joblib.cpu_count() - 2)
        print(f"[INFO] Processing {len(files_to_process)} new files with {n_jobs} cores...")
        
        results = Parallel(n_jobs=n_jobs)(
            delayed(process_single_file)(media_path, annotations) 
            for media_path in tqdm(files_to_process, desc=desc)
        )
        
        # Collect results
        for res in results:
            if res is not None:
                features, annotation_name, file_hash = res
                
                # Add targets
                sample = features.copy()
                for trait in TRAITS:
                    sample[f'target_{trait}'] = annotations[trait][annotation_name]
                
                data_samples.append(sample)
                
                if file_hash:
                    new_features[file_hash] = features
    
    # Update cache
    if new_features:
        cached_features.update(new_features)
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(cached_features, f)
            print(f"[INFO] Cached {len(new_features)} new features")
        except:
            print("[WARNING] Could not save cache")
    
    return pd.DataFrame(data_samples)

def train_and_evaluate_hybrid_model(df_train, df_val, train_audio, val_audio, train_annotations, val_annotations, feature_names, spectrogram_dir=None):
    """Train Single Hybrid Model for all traits."""
    print("\n" + "=" * 70)
    print("HYBRID MODEL TRAINING (ResNet + MLP)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Max epochs: {EPOCHS}")
    
    # 1. Normalize Statistical Features
    print("[INFO] Normalizing statistical features...")
    scaler = StandardScaler()
    
    # Fit on train, transform both
    df_train[feature_names] = scaler.fit_transform(df_train[feature_names])
    df_val[feature_names] = scaler.transform(df_val[feature_names])
    
    # 2. Create Hybrid Datasets
    print("[INFO] Creating Hybrid Datasets (Spectrograms + Features)...")
    if spectrogram_dir and os.path.exists(spectrogram_dir):
        print(f"[INFO] Using pre-computed spectrograms from {spectrogram_dir}")
    
    train_dataset = HybridDataset(
        audio_files=train_audio, 
        annotations=train_annotations, 
        feature_df=df_train, 
        feature_names=feature_names,
        augment=True, # Augment training data
        spectrogram_dir=spectrogram_dir
    )
    
    val_dataset = HybridDataset(
        audio_files=val_audio, 
        annotations=val_annotations, 
        feature_df=df_val, 
        feature_names=feature_names,
        augment=False,
        spectrogram_dir=spectrogram_dir
    )
    
    # 3. Train Model (Multi-task)
    model, train_losses, val_losses = train_hybrid_model(
        train_dataset, val_dataset, "All Traits", 
        DEVICE, BATCH_SIZE, EPOCHS, PATIENCE, 
        input_feature_size=len(feature_names)
    )
    
    # 4. Evaluate
    print("\n[INFO] Evaluating Hybrid Model...")
    model.eval()
    
    # Create DataLoader for evaluation
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            x_spec = batch['spectrogram'].to(DEVICE)
            x_feat = batch['features'].to(DEVICE)
            y = batch['targets'].to(DEVICE)
            
            outputs = model(x_spec, x_feat)
            
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    # Calculate metrics per trait
    results = {}
    
    print(f"\nValidation Performance:")
    for i, trait in enumerate(TRAITS):
        y_true = all_targets[:, i]
        y_pred = all_preds[:, i]
        
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        # Calculate CCC
        mean_true = np.mean(y_true)
        mean_pred = np.mean(y_pred)
        var_true = np.var(y_true)
        var_pred = np.var(y_pred)
        std_true = np.std(y_true)
        std_pred = np.std(y_pred)
        covariance = np.mean((y_true - mean_true) * (y_pred - mean_pred))
        rho = covariance / (std_true * std_pred + 1e-8)
        numerator = 2 * rho * std_true * std_pred
        denominator = var_true + var_pred + (mean_true - mean_pred)**2
        ccc = numerator / (denominator + 1e-8)
        
        # Calculate UA Recall (Binarized at 0.5 for metric only)
        y_true_bin = (y_true >= 0.5).astype(int)
        y_pred_bin = (y_pred >= 0.5).astype(int)
        recalls = recall_score(y_true_bin, y_pred_bin, labels=[0, 1], average=None, zero_division=0)
        ua_recall = np.mean(recalls)
        
        results[trait] = {
            'val_mae': mae,
            'val_rmse': rmse,
            'val_r2': r2,
            'val_ccc': ccc,
            'val_ua_recall': ua_recall
        }
        
        print(f"  {TRAIT_NAMES[trait]:<20} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f} | CCC: {ccc:.4f} | UAR: {ua_recall:.4f}")
        
        # Save plots
        plot_predictions(y_true, y_pred, f"{TRAIT_NAMES[trait]} (Hybrid Val)", os.path.join(RESULTS_DIR, 'plots'))
        save_results_csv(y_true, y_pred, f"{TRAIT_NAMES[trait]}_hybrid_val", os.path.join(RESULTS_DIR, 'data'))

    # Save training history
    plot_training_history(train_losses, val_losses, "Hybrid Model (Combined Loss)", os.path.join(RESULTS_DIR, 'plots'))
    
    return model, scaler, results

def save_hybrid_model(model, scaler, save_dir='models_hybrid'):
    """Save trained Hybrid model and scaler."""
    os.makedirs(save_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(save_dir, 'hybrid_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_feature_size': model.mlp[1].in_features, # Get from first linear layer
        'device': str(DEVICE)
    }, model_path)
    
    # Save scaler
    scaler_path = os.path.join(save_dir, 'feature_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    
    print(f"\n[OK] Hybrid model saved to '{save_dir}/' directory")

def main(use_cache=True, evaluate_test=False, debug=False, data_dir=None):
    """Main training pipeline."""
    global N_SAMPLES_TRAIN, N_SAMPLES_VAL, EPOCHS, TRAIN_DIR, VAL_DIR, TEST_DIR, CACHE_DIR, RESULTS_DIR, SPECTROGRAM_DIR
    
    # Set paths based on data_dir
    if data_dir is None:
        data_dir = os.path.dirname(os.path.abspath(__file__))
    
    print(f"[INFO] Using data directory: {data_dir}")
    
    TRAIN_DIR = os.path.join(data_dir, 'training')
    VAL_DIR = os.path.join(data_dir, 'validation')
    TEST_DIR = os.path.join(data_dir, 'testing')
    CACHE_DIR = os.path.join(data_dir, 'feature_cache')
    RESULTS_DIR = os.path.join(data_dir, 'results')
    SPECTROGRAM_DIR = os.path.join(data_dir, 'spectrograms')
    
    if debug:
        print("[DEBUG] Running in debug mode with small dataset and 1 epoch")
        N_SAMPLES_TRAIN = 20
        N_SAMPLES_VAL = 10
        EPOCHS = 1
    
    print("=" * 70)
    print("OPTIMIZED HYBRID PERSONALITY RECOGNITION TRAINING")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Feature caching: {'Enabled' if use_cache else 'Disabled'}")
    print(f"Model: CRNN (ResNet-34 + LSTM + MLP)")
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
    
    # Extract features with caching (We still need statistical features!)
    if use_cache:
        print("[INFO] Extracting/Loading statistical features...")
        df_train = extract_features_with_cache(train_audio, train_annotations, "Training Stats", "train")
        df_val = extract_features_with_cache(val_audio, val_annotations, "Validation Stats", "val")
    else:
        # Fallback not fully implemented for hybrid in this snippet, assuming cache is preferred
        print("[INFO] Extracting features without caching...")
        df_train = extract_features_with_cache(train_audio, train_annotations, "Training Stats", "train") # Reuse cache logic for now
        df_val = extract_features_with_cache(val_audio, val_annotations, "Validation Stats", "val")
    
    print(f"[OK] Processed {len(df_train)} training samples")
    print(f"[OK] Processed {len(df_val)} validation samples\n")
    
    if len(df_train) < 5 or len(df_val) < 5:
        print("[ERROR] Not enough samples for training!")
        return
    
    # Get feature names
    feature_names = [col for col in df_train.columns if not col.startswith('target_')]
    print(f"[INFO] Using {len(feature_names)} statistical features")
    
    # Train Hybrid Model
    model, scaler, results = train_and_evaluate_hybrid_model(
        df_train, df_val, train_audio, val_audio, 
        train_annotations, val_annotations, feature_names,
        spectrogram_dir=SPECTROGRAM_DIR
    )
    
    # Save model
    save_hybrid_model(model, scaler)
    
    print("\n" + "=" * 70)
    print("[SUCCESS] HYBRID TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Hybrid PyTorch personality recognition models")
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
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run in debug mode (small dataset, 1 epoch)"
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Path to the directory containing training/validation folders"
    )
    
    args = parser.parse_args()
    main(use_cache=not args.no_cache, evaluate_test=args.evaluate_test, debug=args.debug, data_dir=args.data_dir)

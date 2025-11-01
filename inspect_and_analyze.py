"""
Data Inspection and Feature Importance Analysis
Inspects the dataset and identifies most discriminative features per personality trait
"""

import pickle
import pandas as pd
import numpy as np
import os
import glob
import librosa
import subprocess
from tqdm import tqdm
from scipy.signal import find_peaks
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Settings
BASE_DIR = '../First impressions v2'
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
VAL_DIR = os.path.join(BASE_DIR, 'val')
TEST_DIR = os.path.join(BASE_DIR, 'test')

SAMPLE_RATE = 16000
N_MFCC = 13
MAX_AUDIO_LENGTH = 15
N_SAMPLES = 200  # Number of samples for feature analysis

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
TRAIT_NAMES = {
    'openness': 'Openness (O)',
    'conscientiousness': 'Conscientiousness (C)',
    'extraversion': 'Extraversion (E)',
    'agreeableness': 'Agreeableness (A)',
    'neuroticism': 'Neuroticism (N)'
}


def inspect_pkl_file(filepath, file_description, is_annotation=False):
    """Inspects a .pkl file and displays information."""
    print("\n" + "=" * 70)
    print(f"{file_description}")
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
    """Counts audio files (WAV or MP4) in directory structure."""
    audio_count = 0
    for root, dirs, files in os.walk(base_dir):
        # Support both WAV and MP4 files
        audio_files = [f for f in files if f.endswith('.wav') or f.endswith('.mp4')]
        audio_count += len(audio_files)
    return audio_count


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
        
        # 1. MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        for i in range(N_MFCC):
            features[f'mfcc_{i+1}_mean'] = np.mean(mfccs[i])
            features[f'mfcc_{i+1}_std'] = np.std(mfccs[i])
        
        # 2. Pitch features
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
        
        # 3. Energy features
        rms = librosa.feature.rms(y=y)[0]
        features['energy_mean'] = np.mean(rms)
        features['energy_std'] = np.std(rms)
        features['energy_max'] = np.max(rms)
        
        # 4. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features['zcr_mean'] = np.mean(zcr)
        features['zcr_std'] = np.std(zcr)
        
        # 5. Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features['spectral_centroid_mean'] = np.mean(spectral_centroids)
        features['spectral_centroid_std'] = np.std(spectral_centroids)
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)
        
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features['spectral_bandwidth_mean'] = np.mean(spectral_bandwidth)
        
        # 6. Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features['tempo'] = tempo
        
        # 7. Chroma features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features['chroma_mean'] = np.mean(chroma)
        features['chroma_std'] = np.std(chroma)
        
        # 8. Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features['spectral_contrast_mean'] = np.mean(contrast)
        features['spectral_contrast_std'] = np.std(contrast)
        
        # 9. Formant frequencies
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
    except:
        return None


def analyze_feature_importance():
    """Analyze which features are most important for each trait."""
    print("\n" + "=" * 70)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("=" * 70)
    print(f"\nAnalyzing {N_SAMPLES} videos to identify discriminative features...")
    
    # Load annotations
    train_annotations = inspect_pkl_file(
        os.path.join(TRAIN_DIR, 'annotation_training.pkl'),
        "Loading training annotations", is_annotation=False)
    
    if train_annotations is None:
        print("[ERROR] Cannot load annotations!")
        return
    
    # Collect audio files (WAV or MP4)
    print(f"\n[INFO] Collecting audio files...")
    audio_files = []
    for subdir in os.listdir(TRAIN_DIR):
        subdir_path = os.path.join(TRAIN_DIR, subdir)
        if os.path.isdir(subdir_path):
            for inner_dir in os.listdir(subdir_path):
                inner_path = os.path.join(subdir_path, inner_dir)
                if os.path.isdir(inner_path) and not inner_dir.endswith('.zip'):
                    # Try WAV files first, then MP4 files
                    wav_files = glob.glob(os.path.join(inner_path, '*.wav'))
                    mp4_files = glob.glob(os.path.join(inner_path, '*.mp4'))
                    audio_files.extend(wav_files + mp4_files)
                    if len(audio_files) >= N_SAMPLES:
                        break
        if len(audio_files) >= N_SAMPLES:
            break
    
    audio_files = audio_files[:N_SAMPLES]
    print(f"[OK] Found {len(audio_files)} audio files")
    
    # Extract features
    print(f"\n[INFO] Extracting features from audio files...")
    data_samples = []
    
    for media_path in tqdm(audio_files, desc="Processing"):
        # Get base filename (works for both .wav and .mp4)
        base_name = os.path.basename(media_path)
        # Try both extensions for annotation lookup
        wav_name = base_name.replace('.mp4', '.wav') if base_name.endswith('.mp4') else base_name
        mp4_name = base_name.replace('.wav', '.mp4') if base_name.endswith('.wav') else base_name
        
        # Check if annotations exist for this file
        has_all_traits = False
        annotation_name = None
        for name in [base_name, wav_name, mp4_name]:
            if all(name in train_annotations[trait] for trait in TRAITS):
                has_all_traits = True
                annotation_name = name
                break
        
        if not has_all_traits:
            continue
        
        audio_path = get_audio_path(media_path)
        if audio_path is None:
            continue
        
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
        
        sample = features.copy()
        for trait in TRAITS:
            sample[f'target_{trait}'] = train_annotations[trait][annotation_name]
        
        data_samples.append(sample)
        
        # Clean up temp file if we extracted from MP4
        if is_temp_file:
            try:
                os.remove(audio_path)
            except:
                pass
    
    if len(data_samples) < 20:
        print(f"\n[ERROR] Not enough samples. Only processed {len(data_samples)} videos.")
        return
    
    print(f"\n[OK] Successfully processed {len(data_samples)} videos")
    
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
    inspect_pkl_file(train_ann_path, "Training Annotations", is_annotation=True)
    inspect_pkl_file(train_trans_path, "Training Transcriptions", is_annotation=False)
    train_audio = count_audio_files(TRAIN_DIR)
    print(f"\nAudio files found: {train_audio}")
    
    # Validation data
    val_ann_path = os.path.join(VAL_DIR, 'annotation_validation.pkl')
    val_trans_path = os.path.join(VAL_DIR, 'transcription_validation.pkl')
    
    print("\n[VALIDATION DATA]")
    inspect_pkl_file(val_ann_path, "Validation Annotations", is_annotation=True)
    inspect_pkl_file(val_trans_path, "Validation Transcriptions", is_annotation=False)
    val_audio = count_audio_files(VAL_DIR)
    print(f"\nAudio files found: {val_audio}")
    
    # Test data
    test_ann_path = os.path.join(TEST_DIR, 'annotation_test.pkl')
    test_trans_path = os.path.join(TEST_DIR, 'transcription_test.pkl')
    
    print("\n[TEST DATA]")
    inspect_pkl_file(test_ann_path, "Test Annotations", is_annotation=True)
    inspect_pkl_file(test_trans_path, "Test Transcriptions", is_annotation=False)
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



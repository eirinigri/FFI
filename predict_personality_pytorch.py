"""
PyTorch Personality Prediction Script
Use trained PyTorch models to predict Big Five traits from video/audio files
"""

import torch
import torch.nn as nn
import joblib
import numpy as np
import librosa
import subprocess
import os
from scipy.signal import find_peaks

# Settings
SAMPLE_RATE = 16000
N_MFCC = 13
MAX_AUDIO_LENGTH = 15

# Device selection with optimization
def get_optimal_device():
    """Get the best available device for computation."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    
    # Check if MPS (Apple Silicon) is available
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    
    # CPU with optimizations
    torch.set_num_threads(4)  # Limit threads for better performance
    return torch.device('cpu')

DEVICE = get_optimal_device()
print(f"Using device: {DEVICE}")

# Enable optimizations for CPU inference
if DEVICE.type == 'cpu':
    torch.set_num_threads(4)  # Adjust based on your CPU
    torch.backends.mkl.enabled = True if hasattr(torch.backends, 'mkl') else False

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
TRAIT_NAMES = {
    'openness': 'Openness',
    'conscientiousness': 'Conscientiousness',
    'extraversion': 'Extraversion',
    'agreeableness': 'Agreeableness',
    'neuroticism': 'Neuroticism'
}


class PersonalityNet(nn.Module):
    """Neural network for personality trait prediction."""
    
    def __init__(self, input_size=53, hidden_sizes=[128, 64, 32], dropout=0.3):
        super(PersonalityNet, self).__init__()
        self.layers = nn.ModuleList()
        
        # Input layer
        prev_size = input_size
        
        # Hidden layers
        for hidden_size in hidden_sizes:
            self.layers.append(nn.Linear(prev_size, hidden_size))
            self.layers.append(nn.ReLU())
            self.layers.append(nn.Dropout(dropout))
            prev_size = hidden_size
        
        # Output layer
        self.layers.append(nn.Linear(prev_size, 1))
        self.layers.append(nn.Sigmoid())  # Output between 0 and 1
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x.squeeze()


def extract_audio_from_video(video_path, temp_audio_path='temp_prediction_audio.wav'):
    """Extract audio from video file using ffmpeg."""
    try:
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)
        
        command = [
            'ffmpeg', '-i', video_path, '-vn',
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
        print(f"[ERROR] Feature extraction failed: {e}")
        return None


def load_pytorch_model(model_path, scaler_path):
    """Load PyTorch model and scaler."""
    try:
        # Load model checkpoint
        checkpoint = torch.load(model_path, map_location=DEVICE)
        
        # Create model with saved parameters
        model = PersonalityNet(
            input_size=checkpoint.get('input_size', 53),
            hidden_sizes=checkpoint.get('hidden_sizes', [128, 64, 32]),
            dropout=checkpoint.get('dropout', 0.3)
        )
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(DEVICE)
        model.eval()
        
        # Load scaler
        scaler = joblib.load(scaler_path)
        
        return model, scaler
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return None, None


def predict_personality(video_path, model_dir='models_pytorch'):
    """
    Predict Big Five personality traits from a video file using PyTorch models.
    
    Args:
        video_path: Path to video file (.mp4)
        model_dir: Directory containing trained PyTorch models
    
    Returns:
        dict: Personality trait predictions
    """
    print(f"\n{'=' * 70}")
    print(f"PYTORCH PERSONALITY PREDICTION")
    print(f"{'=' * 70}")
    print(f"Video: {os.path.basename(video_path)}")
    print(f"Device: {DEVICE}")
    print(f"\n[INFO] Extracting audio from video...")
    
    # Extract audio
    audio_path = extract_audio_from_video(video_path)
    if audio_path is None:
        print("[ERROR] Failed to extract audio from video!")
        return None
    
    print("[OK] Audio extracted")
    print("[INFO] Extracting audio features...")
    
    # Extract features
    features = extract_all_features(audio_path)
    if features is None:
        print("[ERROR] Failed to extract features!")
        try:
            os.remove(audio_path)
        except:
            pass
        return None
    
    print(f"[OK] Extracted {len(features)} features")
    
    # Convert to array - ensure all values are scalars
    feature_values = []
    for v in features.values():
        if isinstance(v, (list, np.ndarray)):
            feature_values.append(float(v[0]) if len(v) > 0 else 0.0)
        else:
            feature_values.append(float(v))
    
    features_array = np.array(feature_values).reshape(1, -1)
    
    # Load models and predict
    print("\n[INFO] Loading PyTorch models and making predictions...")
    predictions = {}
    
    for trait in TRAITS:
        try:
            model_path = os.path.join(model_dir, f'model_{trait}.pth')
            scaler_path = os.path.join(model_dir, f'scaler_{trait}.pkl')
            
            if not os.path.exists(model_path) or not os.path.exists(scaler_path):
                print(f"[WARNING] PyTorch model files not found for {trait}")
                continue
            
            model, scaler = load_pytorch_model(model_path, scaler_path)
            if model is None:
                continue
            
            # Normalize and predict
            features_scaled = scaler.transform(features_array)
            features_tensor = torch.FloatTensor(features_scaled).to(DEVICE)
            
            with torch.no_grad():
                prediction = model(features_tensor).cpu().numpy()[0]
            
            predictions[trait] = float(prediction)
            
        except Exception as e:
            print(f"[ERROR] Failed to predict {trait}: {e}")
    
    # Clean up
    try:
        os.remove(audio_path)
    except:
        pass
    
    return predictions


def print_results(predictions):
    """Print prediction results in a nice format."""
    if not predictions:
        print("\n[ERROR] No predictions available!")
        return
    
    print(f"\n{'=' * 70}")
    print("PYTORCH PERSONALITY PROFILE - BIG FIVE TRAITS")
    print(f"{'=' * 70}\n")
    
    # Sort by score for better visualization
    sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    
    for trait, score in sorted_predictions:
        trait_name = TRAIT_NAMES[trait]
        bar_length = int(score * 50)
        bar = "█" * bar_length + "░" * (50 - bar_length)
        
        print(f"{trait_name:20s} [{bar}] {score:.3f}")
    
    print(f"\n{'=' * 70}")
    print("INTERPRETATION:")
    print(f"{'=' * 70}")
    print(f"Scores range from 0.0 to 1.0 (higher = stronger trait)")
    print(f"Powered by PyTorch neural networks with {DEVICE} acceleration")
    print(f"\nHighest trait: {TRAIT_NAMES[sorted_predictions[0][0]]} ({sorted_predictions[0][1]:.3f})")
    print(f"Lowest trait:  {TRAIT_NAMES[sorted_predictions[-1][0]]} ({sorted_predictions[-1][1]:.3f})")
    print(f"{'=' * 70}\n")


def predict_batch(video_paths, model_dir='models_pytorch'):
    """Predict personality traits for multiple videos."""
    results = {}
    
    print(f"\n{'=' * 70}")
    print(f"BATCH PYTORCH PERSONALITY PREDICTION")
    print(f"{'=' * 70}")
    print(f"Processing {len(video_paths)} videos...")
    print(f"Device: {DEVICE}\n")
    
    for i, video_path in enumerate(video_paths, 1):
        print(f"[{i}/{len(video_paths)}] Processing: {os.path.basename(video_path)}")
        predictions = predict_personality(video_path, model_dir)
        
        if predictions:
            results[video_path] = predictions
            print(f"✓ Success")
        else:
            print(f"✗ Failed")
        print("-" * 50)
    
    return results


def main():
    """Main prediction interface."""
    import sys
    
    if len(sys.argv) < 2:
        print("\nUSAGE:")
        print("  python predict_personality_pytorch.py <path_to_video.mp4>")
        print("  python predict_personality_pytorch.py <path_to_video.mp4> --model-dir <pytorch_model_directory>")
        print("\nEXAMPLE:")
        print("  python predict_personality_pytorch.py ../testing/_01AyUz9J9I.001.wav")
        print("  python predict_personality_pytorch.py video.mp4 --model-dir models_pytorch")
        print("\nNOTE:")
        print("  Make sure to train PyTorch models first using train_model_pytorch.py")
        print()
        return
    
    video_path = sys.argv[1]
    model_dir = 'models_pytorch'
    
    # Parse optional model directory
    if len(sys.argv) >= 4 and sys.argv[2] == '--model-dir':
        model_dir = sys.argv[3]
    
    if not os.path.exists(video_path):
        print(f"\n[ERROR] Video file not found: {video_path}\n")
        return
    
    if not os.path.exists(model_dir):
        print(f"\n[ERROR] Model directory not found: {model_dir}")
        print("Train PyTorch models first using: python train_model_pytorch.py\n")
        return
    
    # Make prediction
    predictions = predict_personality(video_path, model_dir)
    
    # Print results
    if predictions:
        print_results(predictions)
    else:
        print("\n[ERROR] Prediction failed!\n")


if __name__ == "__main__":
    main()

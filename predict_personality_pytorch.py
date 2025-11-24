"""
PyTorch Personality Prediction Script
Use trained PyTorch models to predict Big Five traits from video/audio files
"""

import torch
import torch.nn as nn
import joblib
import numpy as np
import subprocess
import os
import argparse
import sys

# Import shared components
from models import OptimizedPersonalityNet
from audio_features import extract_all_features

# Settings matching training
SAMPLE_RATE = 16000
N_MFCC = 16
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

# Enable optimizations for CPU inference
if DEVICE.type == 'cpu':
    torch.set_num_threads(4)  # Adjust based on your CPU
    if hasattr(torch.backends, 'mkl'):
        torch.backends.mkl.enabled = True

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']
TRAIT_NAMES = {
    'openness': 'Openness',
    'conscientiousness': 'Conscientiousness',
    'extraversion': 'Extraversion',
    'agreeableness': 'Agreeableness',
    'neuroticism': 'Neuroticism'
}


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


def load_pytorch_model(model_path, scaler_path):
    """Load PyTorch model and scaler."""
    try:
        # Load model checkpoint
        checkpoint = torch.load(model_path, map_location=DEVICE)
        
        # Create model with saved parameters
        model = OptimizedPersonalityNet(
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
    print(f"Input: {os.path.basename(video_path)}")
    print(f"Device: {DEVICE}")
    
    # Check if input is already a WAV file
    if video_path.lower().endswith('.wav'):
        print(f"\n[INFO] Using WAV file directly...")
        audio_path = video_path
    else:
        print(f"\n[INFO] Extracting audio from video...")
        audio_path = extract_audio_from_video(video_path)
        if audio_path is None:
            print("[ERROR] Failed to extract audio from video!")
            return None
        print("[OK] Audio extracted")
    
    print("[INFO] Extracting audio features...")
    
    # Extract features using optimized extractor
    features = extract_all_features(audio_path)
    
    if features is None:
        print("[ERROR] Failed to extract features!")
        try:
            if not video_path.lower().endswith('.wav'):
                os.remove(audio_path)
        except:
            pass
        return None
    
    print(f"[OK] Extracted {len(features)} features")
    
    # Convert to array - ensure all values are scalars
    feature_values = []
    # Ensure consistent order if features is a dict (Python 3.7+ preserves insertion order)
    # Ideally we should use the same feature list order as training, but for now we assume
    # the dictionary keys are consistent or we just take values if it's a flat list.
    # audio_features.py returns a dictionary.
    
    # IMPORTANT: We need to ensure feature order matches training.
    # Since we don't have the feature name list here easily without loading training data,
    # we rely on the fact that audio_features.py returns them in a deterministic order
    # and the scaler expects that same order.
    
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
            try:
                features_scaled = scaler.transform(features_array)
            except ValueError as e:
                print(f"[ERROR] Feature mismatch for {trait}. Model expects {scaler.n_features_in_} features, got {features_array.shape[1]}.")
                continue

            features_tensor = torch.FloatTensor(features_scaled).to(DEVICE)
            
            with torch.no_grad():
                raw_output = model(features_tensor).cpu().numpy()

            if np.isscalar(raw_output):
                prediction_value = float(raw_output)
            else:
                prediction_value = float(np.squeeze(raw_output))

            predictions[trait] = prediction_value
            
        except Exception as e:
            print(f"[ERROR] Failed to predict {trait}: {e}")
    
    # Clean up temp audio file (only if we extracted it from video)
    if not video_path.lower().endswith('.wav'):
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
    if sorted_predictions:
        print(f"\nHighest trait: {TRAIT_NAMES[sorted_predictions[0][0]]} ({sorted_predictions[0][1]:.3f})")
        print(f"Lowest trait:  {TRAIT_NAMES[sorted_predictions[-1][0]]} ({sorted_predictions[-1][1]:.3f})")
    print(f"{'=' * 70}\n")


def main():
    """Main prediction interface."""
    parser = argparse.ArgumentParser(description="Predict personality from video/audio using PyTorch models")
    parser.add_argument("input_file", help="Path to input video (.mp4) or audio (.wav) file")
    parser.add_argument("--model-dir", default="models_pytorch", help="Directory containing trained models")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_file):
        print(f"\n[ERROR] Input file not found: {args.input_file}\n")
        return
    
    if not os.path.exists(args.model_dir):
        print(f"\n[ERROR] Model directory not found: {args.model_dir}")
        print("Train PyTorch models first using: python train_model_pytorch_optimized.py\n")
        return
    
    # Make prediction
    predictions = predict_personality(args.input_file, args.model_dir)
    
    # Print results
    if predictions:
        print_results(predictions)
    else:
        print("\n[ERROR] Prediction failed!\n")


if __name__ == "__main__":
    main()

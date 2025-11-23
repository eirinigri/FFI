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

from audio_feature_utils import (
    MAX_AUDIO_LENGTH,
    N_MFCC,
    SAMPLE_RATE,
    extract_all_features as shared_extract_all_features,
    extract_formants,
)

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
    """Neural network mirroring the training architecture."""

    def __init__(self, input_size=53, hidden_sizes=[128, 64, 32], dropout=0.3):
        super(PersonalityNet, self).__init__()

        layers = []
        prev_size = input_size

        # Input normalization layer aligns with training checkpoints
        layers.append(nn.BatchNorm1d(prev_size))

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze()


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


def extract_all_features(audio_path):
    """Wrapper to preserve existing signature while using shared utilities."""

    def _log_error(exc: Exception) -> None:
        print(f"[ERROR] Feature extraction failed: {exc}")

    return shared_extract_all_features(
        audio_path,
        sample_rate=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        max_audio_length=MAX_AUDIO_LENGTH,
        formant_extractor=extract_formants,
        on_error=_log_error,
    )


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

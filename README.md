# Personality Recognition from Speech

Automatic personality recognition system that predicts Big Five traits (OCEAN) from speech audio using PyTorch neural networks with advanced acoustic feature extraction.

## Overview

This project implements a comprehensive personality recognition pipeline with:

- Advanced LLD (Low-Level Descriptor) feature extraction with statistical functionals
- PyTorch neural networks with GPU acceleration
- Intelligent feature caching for fast iteration
- Support for both audio (.wav) and video (.mp4) inputs
- Praat integration for robust prosodic analysis

## Essential Files

### 1. `inspect_and_analyze.py`

**Inspect dataset & analyze feature importance**

Shows dataset structure and identifies which audio features are most discriminative for each personality trait.

```bash
python inspect_and_analyze.py
```

**Output:**

- Dataset statistics (number of videos, annotations)
- Top 10 features per personality trait with importance scores
- Model performance metrics

---

### 2. `train_model.py`

**Train personality prediction models (RandomForest)**

Trains RandomForest models for all 5 personality traits using 53 audio features.

```bash
python train_model.py
```

**What it does:**

- Extracts 53 audio features from videos (MFCCs, pitch, formants, etc.)
- Trains separate RandomForest models for each Big Five trait
- Evaluates on validation set
- Saves trained models to `models/` directory

**Output:**

- 5 trained models: `model_openness.pkl`, `model_conscientiousness.pkl`, etc.
- 5 feature scalers: `scaler_*.pkl`
- Performance metrics (MAE, RMSE, R²)
- Top 10 features per trait

---

### 2b. `train_model_pytorch_optimized.py` - RECOMMENDED

**Train personality prediction models (PyTorch Neural Networks with Advanced Features)**

FASTER TRAINING: Uses PyTorch neural networks with GPU acceleration, intelligent feature caching, and advanced LLD+functionals extraction.

```bash
python train_model_pytorch_optimized.py
```

**Key Advantages:**

- **Advanced Feature Extraction**: 1000+ features using Polzehl-inspired LLD contours + statistical functionals
- **GPU Acceleration**: Automatic CUDA support for faster training
- **Intelligent Caching**: Extracted features saved automatically - subsequent runs are 10x faster
- **Deep Learning**: Neural networks capture complex patterns in rich feature space
- **Early Stopping**: Prevents overfitting automatically
- **Learning Rate Scheduling**: Adaptive optimization
- **Praat Integration**: Robust HNR and formant extraction via parselmouth

**Feature Extraction Pipeline:**

1. LLD Contours (frame-level): intensity, pitch, spectral features, MFCC(16), ZCR, HNR, formants F1-F5
2. Deltas and delta-deltas for temporal dynamics
3. Statistical functionals: mean, median, std, max, min, range, IQR, skewness, kurtosis
4. DCT coefficients (10) for contour shape
5. Robust linear regression (slope, error) for trend analysis
6. Pitch-specific metrics: positive/negative slopes, detrended std
7. Segmentation: all frames, voiced frames, unvoiced frames

**Output:**

- 5 PyTorch models: `models_pytorch/model_*.pth`
- 5 feature scalers: `models_pytorch/scaler_*.pkl`
- Cached features: `feature_cache/train_features.pkl`, `feature_cache/val_features.pkl`

**Cache Management:**

```bash
python manage_cache.py info      # View cache status
python manage_cache.py clear     # Clear all cached features
python manage_cache.py validate  # Check cache integrity

# To force re-extraction with new feature extractor:
python train_model_pytorch_optimized.py --no-cache
```

---

### 3. `predict_personality.py`

**Predict personality from new videos (RandomForest)**

Uses trained RandomForest models to predict Big Five personality traits from any video file.

```bash
python predict_personality.py <path_to_video.mp4>
```

**Example:**

```bash
python predict_personality.py "../First impressions v2/train/train-1/training80_01/_uNup91ZYw0.002.mp4"
```

---

### 3b. `predict_personality_pytorch.py` ⚡**NEW: PyTorch Predictions**

**Predict personality from new videos (PyTorch Neural Networks)**

**FASTER & MORE ACCURATE**: Uses trained PyTorch neural networks for prediction.

```bash
python predict_personality_pytorch.py <path_to_video.mp4>
```

**Example:**

```bash
python predict_personality_pytorch.py "../testing/_01AyUz9J9I.001.wav"
python predict_personality_pytorch.py video.mp4 --model-dir models_pytorch
```

**Key Advantages:**

- **GPU Acceleration**: Faster inference on supported hardware
- **Better Accuracy**: Neural networks often outperform RandomForest
- **Batch Processing**: Can process multiple videos efficiently

---

### 4. `manage_cache.py` ** Cache Management**

**Manage cached audio features**

```bash
python manage_cache.py info      # Show cache information
python manage_cache.py clear     # Clear all cached features
python manage_cache.py validate  # Validate cache integrity
python manage_cache.py summary   # Create detailed cache summary
```

**Cache Benefits:**

- **10x Faster Re-training**: Features extracted once, reused forever
- **Automatic Invalidation**: Cache updates when audio files change
- **Storage Efficient**: Compressed pickle format

**Output:**

```
======================================================================
PERSONALITY PROFILE - BIG FIVE TRAITS
======================================================================

Openness             [███████████████████████████████████████░░░░░░░░░░░] 0.789
Neuroticism          [████████████████████████████████████░░░░░░░░░░░░░░] 0.721
Conscientiousness    [███████████████████████████████████░░░░░░░░░░░░░░░] 0.713
Agreeableness        [█████████████████████████████████░░░░░░░░░░░░░░░░░] 0.678
Extraversion         [█████████████████████████████████░░░░░░░░░░░░░░░░░] 0.662
```

---

## Quick Start

### 1. Setup Environment

```bash
cd FFI
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train Models (Recommended: PyTorch with Advanced Features)

```bash
python train_model_pytorch_optimized.py
```

This will:
- Extract 1000+ advanced features from training/validation audio
- Cache features for fast re-training
- Train 5 neural network models (one per trait)
- Save models to `models_pytorch/`

### 3. Make Predictions

```bash
python predict_personality_pytorch.py path/to/audio.wav
python predict_personality_pytorch.py path/to/video.mp4
```

### 4. Manage Cache (Optional)

```bash
python manage_cache.py info     # View cache statistics
python manage_cache.py clear    # Clear cache to re-extract features
```

---

## Advanced Feature Extraction

### LLD (Low-Level Descriptor) Contours

Frame-by-frame acoustic features extracted every 10ms:

1. **Intensity**: Voice energy contour
2. **Pitch**: F0 via pyin algorithm with piptrack fallback
3. **Spectral Features**:
   - Spectral centroid (brightness)
   - Spectral rolloff (frequency distribution)
   - Spectral bandwidth (voice quality)
   - Spectral flux (temporal change)
4. **MFCCs**: 16 coefficients for timbral characteristics
5. **Zero Crossing Rate**: Voice harshness measure
6. **HNR** (Harmonics-to-Noise Ratio): Voice quality via Praat
7. **Formants**: F1-F5 frequency and bandwidth via Praat Burg method

### Statistical Functionals

For each LLD contour (raw, delta, delta-delta):

- **Central Tendency**: mean, median
- **Dispersion**: standard deviation, range, IQR
- **Distribution Shape**: skewness, kurtosis
- **Extrema**: maximum, minimum
- **Contour Shape**: DCT coefficients (10)
- **Trend**: robust linear regression slope and error
- **Pitch Dynamics**: mean positive/negative slopes, absolute mean, detrended std

### Segmentation

Features computed over three temporal contexts:

1. **All frames**: Complete audio segment
2. **Voiced frames**: Speech-like regions (pitch detected)
3. **Unvoiced frames**: Silence and unvoiced consonants
4. **Formants**: Extracted only from voiced frames for accuracy

### Total Feature Count

Approximately 1000+ features per audio file, providing rich acoustic representation for personality modeling.

---

## The 53 Audio Features (Legacy RandomForest Models)

### Feature Categories:

1. **MFCCs (26)** - Speech timbre and spectral characteristics
2. **Pitch (5)** - Fundamental frequency statistics
3. **Energy (3)** - Voice loudness and dynamics
4. **Zero Crossing Rate (2)** - Voice harshness/smoothness
5. **Spectral (5)** - Voice brightness and texture
6. **Tempo (1)** - Speaking rate
7. **Chroma (2)** - Pitch class distribution
8. **Spectral Contrast (2)** - Voice texture details
9. **Formants (8)** - Vocal tract resonances (F1-F4)

---

## Big Five Personality Traits (OCEAN)

- **O - Openness**: Creativity, curiosity, open-mindedness
- **C - Conscientiousness**: Organization, discipline, reliability
- **E - Extraversion**: Sociability, energy, talkativeness
- **A - Agreeableness**: Friendliness, cooperation, empathy
- **N - Neuroticism**: Anxiety, emotional instability, stress

---

## Key Findings

### Most Important Feature

**`mfcc_3_std`** (speech texture variation) is the #1 feature for ALL five traits.

### Best Predicted Traits

1. **Extraversion** (R² = 0.25) - Strong acoustic markers
2. **Neuroticism** (R² = 0.25) - Emotional variation detectable

### Hardest to Predict

1. **Agreeableness** (R² = 0.08) - Subtle acoustic differences
2. **Conscientiousness** (R² = 0.12) - Less directly expressed in voice

### Formants Matter

- **F1** (mouth openness) → predicts Extraversion
- **F4** (voice brightness) → predicts Conscientiousness & Extraversion

---

## Dataset Structure

```
First impressions v2/
  train/
    - annotation_training.pkl
    - transcription_training.pkl
    - train-1/, train-2/, ... (video directories)

  val/
    - annotation_validation.pkl
    - transcription_validation.pkl
    - val-1/, val-2/ (video directories)

  test/
    - annotation_test.pkl
    - transcription_test.pkl
    - test-1/, test-2/ (video directories)
```

---

## Requirements

```bash
pip install -r requirements.txt
```

**Core Dependencies:**

- Python 3.8+
- PyTorch 2.0+ (with CUDA support optional)
- librosa (audio processing)
- praat-parselmouth (Praat integration)
- scikit-learn (preprocessing, legacy models)
- numpy, pandas, scipy
- tqdm (progress bars)
- joblib (model persistence)
- ffmpeg (for video to audio conversion)

**Installation:**

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify Praat integration
python -c "import parselmouth; print(parselmouth.__version__)"
```

---

## Using Trained Models in Your Code

```python
import torch
import numpy as np
import joblib
from train_model_pytorch_optimized import OptimizedPersonalityNet, extract_all_features

# Load model and scaler
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_path = 'models_pytorch/model_extraversion.pth'
scaler_path = 'models_pytorch/scaler_extraversion.pkl'

# Load checkpoint
checkpoint = torch.load(model_path, map_location=device)
input_size = checkpoint['input_size']

# Create and load model
model = OptimizedPersonalityNet(
    input_size=input_size,
    hidden_sizes=[128, 64, 32],
    dropout=0.3
).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load scaler
scaler = joblib.load(scaler_path)

# Extract features from audio
features = extract_all_features('audio.wav')
if features is not None:
    # Convert to array
    feature_values = np.array(list(features.values())).reshape(1, -1)
    
    # Scale features
    features_scaled = scaler.transform(feature_values)
    
    # Predict
    with torch.no_grad():
        features_tensor = torch.FloatTensor(features_scaled).to(device)
        prediction = model(features_tensor).cpu().numpy()[0][0]
    
    print(f"Extraversion: {prediction:.3f}")
```

---

## Project Structure

```
FFI/
  - train_model_pytorch_optimized.py  [MAIN: PYTORCH TRAINING WITH ADVANCED FEATURES]
  - predict_personality_pytorch.py    [PYTORCH PREDICTION]
  - manage_cache.py                   [CACHE MANAGEMENT]
  
  - train_model.py                    [LEGACY: RANDOMFOREST TRAINING]
  - train_model_pytorch.py            [LEGACY: PYTORCH WITH 53 FEATURES]
  - predict_personality.py            [LEGACY: RANDOMFOREST PREDICTION]
  - inspect_and_analyze.py            [DATA INSPECTION & ANALYSIS]
  
  - convert_mp4_to_wav.py             [UTILITY: VIDEO TO AUDIO]
  - README.md                         [THIS FILE]
  - requirements.txt                  [DEPENDENCIES]
  - PYTORCH_RULES.md                  [PYTORCH CODING GUIDELINES]

  models/                             [LEGACY RANDOMFOREST MODELS]
    - model_*.pkl
    - scaler_*.pkl

  models_pytorch/                     [PYTORCH NEURAL NETWORK MODELS]
    - model_*.pth
    - scaler_*.pkl

  feature_cache/                      [CACHED EXTRACTED FEATURES]
    - train_features.pkl
    - val_features.pkl

  training/                           [TRAINING DATA]
    - annotation_training.pkl
    - transcription_training.pkl
    - *.wav files

  validation/                         [VALIDATION DATA]
    - annotation_validation.pkl
    - transcription_validation.pkl
    - *.wav files

  testing/                            [TEST DATA]
    - annotation_test.pkl
    - transcription_test.pkl
    - *.wav files
```

---

## Notes

- Training uses 6000 samples, validation uses 2000 samples
- PyTorch models use dynamic input sizing based on feature count
- Features are normalized using StandardScaler per trait
- Audio is resampled to 16kHz, limited to 15 seconds max
- All models predict continuous scores (0.0 to 1.0)
- Feature extraction uses 25ms frames with 10ms hop length
- Praat integration provides robust HNR and formant analysis
- Cache is automatically invalidated when audio files change

## Performance Notes

**Feature Extraction:**
- Initial extraction: ~1-2 seconds per audio file
- With caching: ~1ms per cached file (1000x speedup)
- Cache is persistent across training runs

**Training:**
- CPU: ~20-40 seconds per trait (6000 samples)
- GPU (CUDA): ~5-10 seconds per trait
- Early stopping typically converges in 50-100 epochs

**Model Architecture:**
- Input: Dynamic (1000+ features with advanced extraction)
- Hidden layers: [128, 64, 32] with BatchNorm and Dropout
- Output: Single regression value (0.0-1.0)
- Optimizer: AdamW with ReduceLROnPlateau scheduler

---

Made with PyTorch, librosa, Praat-parselmouth, and scikit-learn

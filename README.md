# Personality Recognition from Speech

Automatic personality recognition system that predicts Big Five traits (OCEAN) from speech audio using machine learning.

## The 3 Essential Files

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
**Train personality prediction models**

Trains RandomForest models for all 5 personality traits using 53 audio features.

```bash
python train_model.py
```

**What it does:**
- Extracts 53 audio features from videos (MFCCs, pitch, formants, etc.)
- Trains separate models for each Big Five trait
- Evaluates on validation set
- Saves trained models to `models/` directory

**Output:**
- 5 trained models: `model_openness.pkl`, `model_conscientiousness.pkl`, etc.
- 5 feature scalers: `scaler_*.pkl`
- Performance metrics (MAE, RMSE, R²)
- Top 10 features per trait

---

### 3. `predict_personality.py`
**Predict personality from new videos**

Uses trained models to predict Big Five personality traits from any video file.

```bash
python predict_personality.py <path_to_video.mp4>
```

**Example:**
```bash
python predict_personality.py "../First impressions v2/train/train-1/training80_01/_uNup91ZYw0.002.mp4"
```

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
cd /Users/pswmi64/Desktop/kaf10/FFI
source venv/bin/activate
```

### 2. Inspect Data & Analyze Features
```bash
python inspect_and_analyze.py
```

### 3. Train Models
```bash
python train_model.py
```

### 4. Make Predictions
```bash
python predict_personality.py <video.mp4>
```

---

## The 53 Audio Features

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

- Python 3.7+
- librosa
- scikit-learn
- numpy, pandas
- tqdm
- joblib
- ffmpeg (for audio extraction)

Install: `pip install -r requirements.txt`

---

## Using Trained Models in Your Code

```python
import joblib
import numpy as np
from predict_personality import extract_all_features, extract_audio_from_video

# Load model
model = joblib.load('models/model_extraversion.pkl')
scaler = joblib.load('models/scaler_extraversion.pkl')

# Extract features
audio_path = extract_audio_from_video('video.mp4')
features = extract_all_features(audio_path)

# Convert to array
feature_values = [float(v) if not isinstance(v, (list, np.ndarray)) 
                  else float(v[0]) for v in features.values()]
features_array = np.array(feature_values).reshape(1, -1)

# Predict
features_scaled = scaler.transform(features_array)
prediction = model.predict(features_scaled)[0]

print(f"Extraversion: {prediction:.3f}")
```

---

## Project Structure

```
FFI/
  - inspect_and_analyze.py    [1. DATA INSPECTION & FEATURE ANALYSIS]
  - train_model.py            [2. MODEL TRAINING]
  - predict_personality.py    [3. PERSONALITY PREDICTION]
  - README.md                 [THIS FILE]
  
  models/                     [TRAINED MODELS]
    - model_*.pkl
    - scaler_*.pkl
  
  venv/                       [PYTHON ENVIRONMENT]
```

---

## Notes

- Training uses 500 samples, validation uses 138 samples
- Models are RandomForest regressors (200 trees, depth=15)
- Features are normalized using StandardScaler
- Audio is resampled to 16kHz, limited to 15 seconds
- All models predict continuous scores (0.0 to 1.0)

---

Made with Python, scikit-learn, and librosa

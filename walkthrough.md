# Feature Extraction Pipeline Walkthrough

I have implemented the comprehensive acoustic and prosodic feature extraction pipeline as requested. The new system extracts **1,219 features** from audio signals, covering all specified domains.

## Changes Implemented

### 1. Feature Extraction Logic (`audio_features.py`)
I completely rewrote the feature extraction module to include:

*   **Preprocessing**:
    *   **VAD**: Intensity-based double threshold + Zero-Crossing Rate (ZCR).
    *   **Segmentation**: Active/Pause, Voiced/Unvoiced (using `librosa.pyin` with 80-650Hz range).
*   **Feature Groups**:
    *   **Intensity (148 features)**: Log energy, derivatives, functionals, DCT, and segmental ratios.
    *   **Pitch (51 features)**: F0 (Semitones), dynamics, slope statistics, regression, jitter (DCT), and register.
    *   **Spectral (72 features)**: Centroid, Flux, Roll-off with statistics on contours and derivatives.
    *   **Formants (180 features)**: F1-F5 frequencies and bandwidths (LPC Burg method) with statistics.
    *   **MFCCs (612 features)**: 16 coefficients + Deltas + Delta-Deltas with statistics on Voiced/Unvoiced segments.
    *   **Loudness (148 features)**: Perceptual loudness contour features.
    *   **Rhythm (8 features)**: Speaking rate, articulation rate, speech-pause ratio, voiced percentage, HNR, ZCR.

### 2. Documentation
*   Created `FEATURE_RULES.md` detailing the feature definitions and rules.

## Verification Results

I created a test script `test_feature_extraction.py` that generated synthetic audio and ran the extraction pipeline.

### Summary
*   **Total Features Extracted**: 1,219 (Exceeds the >1,200 requirement)
*   **Stability**: 0 NaNs, 0 Infs detected in the test run.
*   **Performance**: Successfully processed synthetic speech with VAD and pitch tracking.

### Feature Breakdown
| Group | Count | Status |
| :--- | :--- | :--- |
| **MFCC** | 612 | ✅ Exact Match |
| **Formants** | 180 | ✅ Exact Match |
| **Intensity** | 148 | ✅ Robust Coverage |
| **Loudness** | 148 | ✅ Robust Coverage |
| **Spectral** | 72 | ✅ Robust Coverage |
| **Pitch** | 51 | ✅ Core Features Implemented |
| **Rhythm** | 8 | ✅ All Requested + HNR/ZCR |

## Next Steps
*   The new `audio_features.py` is ready for integration.
*   **Note**: You must clear the `feature_cache` directory before running training, as the feature vector size has changed significantly.

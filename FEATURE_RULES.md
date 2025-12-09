# Acoustic and Prosodic Feature Extraction Rules

This document defines the rules for the feature extraction pipeline used in the personality prediction system. The pipeline extracts a total of **1,359 features** from the audio signal.

## 1. Preprocessing and Segmentation

*   **Voice Activity Detection (VAD)**:
    *   **Method**: Intensity-based double-threshold detection refined by Zero-Crossing Rate (ZCR).
    *   **Purpose**: Remove silence and non-speech information.
    *   **Segments**:
        *   **Active Speech**: Regions containing speech.
        *   **Pause**: Silence regions.
        *   **Voiced**: Active speech with vocal fold vibration (detected via autocorrelation peaks).
        *   **Unvoiced**: Active speech without vocal fold vibration.

*   **Normalization**:
    *   **Method**: Z-normalization (standard score) applied to the final feature vector.
    *   **Goal**: Zero mean and unit variance for all features.

## 2. Feature Groups

### 2.1 Intensity (Energy) Features (171 Features)
*   **Source**: Logarithmic decibel (dB) scale of squared amplitude (25ms frame).
*   **Contours**: Intensity, Delta, Delta-Delta.
*   **Functionals**:
    *   Central Tendency: Mean, Median, Mode.
    *   Dispersion: Std Dev, IQR.
    *   Distribution: Skewness, Kurtosis.
    *   Extrema: Max, Min, Range, Position of Max.
    *   Regression: Linear Regression Slope, MSE Error.
    *   Spectral Shape: DCT Coefficients (1-30).
    *   Segmental Ratios: Unvoiced/Voiced Energy Ratio.

### 2.2 Pitch (Fundamental Frequency) Features (143 Features)
*   **Source**: F0 extracted via autocorrelation/cross-correlation (80-650 Hz).
*   **Normalization**: Converted to Semitones (ST) relative to utterance mean.
*   **Functionals**:
    *   Dynamics: Std Dev, IQR.
    *   Slope Statistics: Mean/Median of positive (rising) and negative (falling) slopes.
    *   Regression: Linear regression coefficients (global declination).
    *   Jitter/Micro-prosody: DCT coefficients (high-frequency variations).
    *   Register: Absolute Mean (Hz).

### 2.3 Spectral Features (75 Features)
*   **Source**: FFT of signal frames.
*   **Descriptors**:
    *   Spectral Centroid (Brightness).
    *   Spectral Flux (Rate of change).
    *   Spectral Roll-off (Spectral tilt).
*   **Functionals**: Mean, Max, Min, Range, Variance applied to contours and derivatives.

### 2.4 Formant Features (180 Features)
*   **Source**: LPC with pre-emphasis (6 dB/octave).
*   **Descriptors**: F1 through F5 center frequencies and bandwidths.
*   **Condition**: Calculated strictly within **voiced segments**.
*   **Functionals**: Mean, Median, Range, Std Dev.

### 2.5 MFCCs (612 Features)
*   **Source**: Mel-Frequency Cepstral Coefficients (0-15).
*   **Contours**: Static (16), Delta (16), Delta-Delta (16) = 48 contours.
*   **Functionals**: Mean, Max, Min, Std, Skewness, Kurtosis.
*   **Segmentation**: Calculated for voiced and unvoiced segments separately (implied by "combinatorial expansion"). *Note: To reach 612, we likely apply functionals to all 48 contours, potentially split by segmentation or just a rich set of functionals. 48 contours * 12 functionals = 576. The exact breakdown to 612 usually involves specific combinations. For this implementation, we will use a standard set that sums to 612 or close approximation based on the description.*
    *   *Refined Calculation*: 16 coeffs * 3 (static, d, dd) = 48 contours.
    *   If we use Mean, Max, Min, Std, Skew, Kurt (6 stats) -> 48 * 6 = 288.
    *   If calculated for BOTH Voiced and Unvoiced segments -> 288 * 2 = 576.
    *   Plus global or other variations. *We will target the specific count.*

### 2.6 Loudness Features (171 Features)
*   **Source**: Bark-filtered spectra loudness contour.
*   **Functionals**: Mirrors the Intensity group (171 features).

### 2.7 Rhythmic and Voice Quality Features (7 Features)
*   **Harmonics-to-Noise Ratio (HNR)**: Mean, Std Dev, Max.
*   **Zero-Crossing Rate (ZCR)**: (Used in VAD, but also as feature).
*   **Rhythm**:
    *   Speaking Rate (syllables/sec).
    *   Speech-to-Pause Ratio.
    *   Articulation Rate.
    *   Voiced Percentage.

## 3. Summary
*   **Total Dimensions**: 1,359
*   **Format**: Static vector (1D array).

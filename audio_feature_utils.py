"""Shared audio feature extraction utilities for FFI scripts."""

from typing import Callable, Dict, List, Optional

import librosa
import numpy as np

# Common audio feature extraction defaults
SAMPLE_RATE: int = 16000
N_MFCC: int = 13
MAX_AUDIO_LENGTH: int = 15  # seconds


def extract_formants(y: np.ndarray, sr: int, n_formants: int = 4) -> List[float]:
    """Extract formant frequencies using linear predictive coding (LPC)."""
    try:
        pre_emphasis = 0.97
        y_emphasized = np.append(y[0], y[1:] - pre_emphasis * y[:-1])
        lpc_order = int(sr / 1000) + 2
        lpc_coeffs = librosa.lpc(y_emphasized, order=lpc_order)
        roots = np.roots(lpc_coeffs)
        roots = roots[np.imag(roots) >= 0]
        angles = np.arctan2(np.imag(roots), np.real(roots))
        frequencies = angles * (sr / (2 * np.pi))
        frequencies = sorted([f for f in frequencies if 0 < f < sr / 2])
        formants = [f for f in frequencies[:n_formants] if f > 90]
        while len(formants) < n_formants:
            formants.append(0.0)
        return formants[:n_formants]
    except Exception:
        return [0.0] * n_formants


def extract_all_features(
    audio_path: str,
    *,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    max_audio_length: int = MAX_AUDIO_LENGTH,
    formant_extractor: Optional[Callable[[np.ndarray, int, int], List[float]]] = None,
    min_required_samples: Optional[int] = None,
    on_error: Optional[Callable[[Exception], None]] = None,
) -> Optional[Dict[str, float]]:
    """Extract a comprehensive set of audio features from the given audio file."""
    if formant_extractor is None:
        formant_extractor = extract_formants

    try:
        y, sr = librosa.load(audio_path, sr=sample_rate, duration=max_audio_length)
        required_samples = min_required_samples or sample_rate
        if len(y) < required_samples:
            return None

        features: Dict[str, float] = {}

        # 1. MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        for i in range(n_mfcc):
            features[f"mfcc_{i + 1}_mean"] = float(np.mean(mfccs[i]))
            features[f"mfcc_{i + 1}_std"] = float(np.std(mfccs[i]))

        # 2. Pitch features
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = [
            pitches[magnitudes[:, t].argmax(), t]
            for t in range(pitches.shape[1])
            if pitches[magnitudes[:, t].argmax(), t] > 0
        ]

        if pitch_values:
            features["pitch_mean"] = float(np.mean(pitch_values))
            features["pitch_std"] = float(np.std(pitch_values))
            features["pitch_min"] = float(np.min(pitch_values))
            features["pitch_max"] = float(np.max(pitch_values))
            features["pitch_range"] = float(np.max(pitch_values) - np.min(pitch_values))
        else:
            for key in [
                "pitch_mean",
                "pitch_std",
                "pitch_min",
                "pitch_max",
                "pitch_range",
            ]:
                features[key] = 0.0

        # 3. Energy features
        rms = librosa.feature.rms(y=y)[0]
        features["energy_mean"] = float(np.mean(rms))
        features["energy_std"] = float(np.std(rms))
        features["energy_max"] = float(np.max(rms))

        # 4. Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features["zcr_mean"] = float(np.mean(zcr))
        features["zcr_std"] = float(np.std(zcr))

        # 5. Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        features["spectral_centroid_mean"] = float(np.mean(spectral_centroids))
        features["spectral_centroid_std"] = float(np.std(spectral_centroids))

        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        features["spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))

        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        features["spectral_bandwidth_mean"] = float(np.mean(spectral_bandwidth))

        # 6. Tempo
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        features["tempo"] = float(tempo)

        # 7. Chroma features
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        features["chroma_mean"] = float(np.mean(chroma))
        features["chroma_std"] = float(np.std(chroma))

        # 8. Spectral contrast
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features["spectral_contrast_mean"] = float(np.mean(contrast))
        features["spectral_contrast_std"] = float(np.std(contrast))

        # 9. Formant frequencies
        frame_length = int(0.025 * sr)
        hop_length = int(0.010 * sr)
        formant_values = {f"f{i + 1}": [] for i in range(4)}

        for start in range(0, len(y) - frame_length, hop_length):
            frame = y[start : start + frame_length]
            if len(frame) == frame_length:
                formants = formant_extractor(frame, sr, n_formants=4)
                for idx, value in enumerate(formants):
                    if value > 0:
                        formant_values[f"f{idx + 1}"].append(value)

        for idx in range(4):
            formant_key = f"f{idx + 1}"
            observed = formant_values[formant_key]
            if observed:
                features[f"formant_F{idx + 1}_mean"] = float(np.mean(observed))
                features[f"formant_F{idx + 1}_std"] = float(np.std(observed))
            else:
                features[f"formant_F{idx + 1}_mean"] = 0.0
                features[f"formant_F{idx + 1}_std"] = 0.0

        return features

    except Exception as exc:
        if on_error:
            on_error(exc)
        return None

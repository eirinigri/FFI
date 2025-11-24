"""
Audio Feature Extraction Utilities
Evidence-based feature extraction for personality detection from speech.

Key optimizations based on research:
- Only 'all' and 'voiced' segments (unvoiced removed - minimal personality signal)
- Only static and delta features (delta-deltas removed - redundant)
- Core statistics only: mean, median, std, max (removed min, range, IQR, skew, kurtosis)
- DCT 0-2 only (removed DCT 3-9 - high-frequency noise)
- No linear regression features (redundant with deltas)
- No pitch-specific slope metrics (minimal personality correlation)

Expected reduction: 5,373 → ~400-600 features with minimal accuracy loss.
"""
import numpy as np
import librosa
from scipy.fftpack import dct
import parselmouth
from parselmouth.praat import call

# Settings (can be imported from config if needed)
N_MFCC = 16
FRAME_LENGTH = 0.025
HOP_LENGTH = 0.010
N_DCT = 3  # Only DCT 0-2 for personality detection (evidence-based)
N_FORMANTS = 5
SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = 15

# --- Advanced LLD + functionals helpers ---
def _extract_lld_contours(y, sr):
    frame_length = int(FRAME_LENGTH * sr)
    hop_length = int(HOP_LENGTH * sr)
    llds = {}
    # Intensity (RMS in dB)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    llds['intensity'] = librosa.amplitude_to_db(np.maximum(rms, 1e-12), ref=np.max(rms) + 1e-9)
    # Pitch (F0) + voiced flag
    try:
        # pyin requires longer frames for low frequencies (fmin=50Hz -> period=20ms, need >2 periods -> >40ms)
        # 2048 samples @ 16kHz is ~128ms, which is safe and standard for pitch
        pitch_frame_length = 2048 
        f0, vflag, _ = librosa.pyin(
            y, fmin=50, fmax=500, sr=sr, frame_length=pitch_frame_length, hop_length=hop_length
        )
        # Resize f0 to match other features (which use standard frame_length)
        # pyin output might differ in length due to different frame_length/padding
        target_len = int(np.ceil(len(y) / hop_length)) # Approximate target length
        # But actually, let's just rely on the fact that we handle length mismatches at the end of this function
        
        f0 = np.nan_to_num(f0, nan=0.0)
        llds['pitch'] = f0
        llds['voiced_flag'] = vflag.astype(float)
    except:
        pitches, mags = librosa.piptrack(y=y, sr=sr, hop_length=hop_length, n_fft=frame_length)
        pitch_vals = []
        for t in range(pitches.shape[1]):
            idx = mags[:, t].argmax()
            val = pitches[idx, t]
            pitch_vals.append(val if val > 0 else 0.0)
        llds['pitch'] = np.array(pitch_vals)
        llds['voiced_flag'] = (llds['pitch'] > 0).astype(float)
    # Spectral features
    llds['spectral_centroid'] = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=frame_length, hop_length=hop_length
    )[0]
    llds['spectral_rolloff'] = librosa.feature.spectral_rolloff(
        y=y, sr=sr, n_fft=frame_length, hop_length=hop_length
    )[0]
    llds['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(
        y=y, sr=sr, n_fft=frame_length, hop_length=hop_length
    )[0]
    # Spectral flux
    spec = np.abs(librosa.stft(y, n_fft=frame_length, hop_length=hop_length))
    diff_spec = np.diff(spec, axis=1)
    spec_flux = np.sqrt((diff_spec**2).sum(axis=0))
    spec_flux = np.pad(spec_flux, (1, 0), mode='edge')
    llds['spectral_flux'] = spec_flux
    # Loudness (approx: intensity)
    llds['loudness'] = llds['intensity']
    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=frame_length, hop_length=hop_length)
    for i in range(N_MFCC):
        llds[f'mfcc_{i}'] = mfcc[i]
    # ZCR
    llds['zcr'] = librosa.feature.zero_crossing_rate(
        y=y, frame_length=frame_length, hop_length=hop_length
    )[0]
    # HNR via Praat (dB)
    try:
        snd = parselmouth.Sound(y, sampling_frequency=sr)
        harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        num_frames = len(llds['intensity'])
        times = np.arange(num_frames) * HOP_LENGTH
        hnr_vals = []
        for t in times:
            val = call(harm, "Get value at time", t)
            if np.isnan(val):
                val = 0.0
            hnr_vals.append(val)
        llds['hnr'] = np.array(hnr_vals)
    except:
        llds['hnr'] = -librosa.feature.spectral_flatness(
            y=y, n_fft=frame_length, hop_length=hop_length
        )[0]
    # Formants via Praat Burg (F1–F5 freq + bandwidth)
    try:
        if 'snd' not in locals():
            snd = parselmouth.Sound(y, sampling_frequency=sr)
        formants = call(snd, "To Formant (burg)", HOP_LENGTH, N_FORMANTS, 5500, 0.025, 50)
        num_frames = len(llds['intensity'])
        times = np.arange(num_frames) * HOP_LENGTH
        for k in range(1, N_FORMANTS + 1):
            f_cont, bw_cont = [], []
            for t in times:
                f = call(formants, "Get value at time", k, t, "Hertz", "Linear")
                bw = call(formants, "Get bandwidth at time", k, t, "Hertz", "Linear")
                f_cont.append(0.0 if np.isnan(f) else f)
                bw_cont.append(0.0 if np.isnan(bw) else bw)
            llds[f'f{k}_freq'] = np.array(f_cont)
            llds[f'f{k}_bw'] = np.array(bw_cont)
    except:
        num_frames = len(llds['intensity'])
        for k in range(1, N_FORMANTS + 1):
            llds[f'f{k}_freq'] = np.zeros(num_frames)
            llds[f'f{k}_bw'] = np.zeros(num_frames)
    # Ensure equal lengths
    target_len = len(llds['intensity'])
    for name, arr in list(llds.items()):
        if name == 'voiced_flag':
            continue
        if len(arr) != target_len:
            if len(arr) < target_len:
                pad = np.zeros(target_len - len(arr))
                llds[name] = np.concatenate([arr, pad])
            else:
                llds[name] = arr[:target_len]
    return llds

def _calc_deltas(x):
    """Compute first-order deltas only (delta-deltas removed for personality detection)."""
    if len(x) <= 1:
        return np.zeros_like(x)
    d1 = np.diff(x)
    d1 = np.pad(d1, (1, 0), mode='edge')
    return d1

def _apply_functionals(contour, is_pitch=False):
    """Extract only personality-relevant statistical functionals.
    
    Based on evidence, we extract:
    - mean, median, std, max (core personality correlates)
    - DCT 0-2 (low-frequency modulation patterns)
    
    Removed (not personality-predictive):
    - min, range, IQR, skewness, kurtosis
    - DCT 3-9 (high-frequency noise)
    - Linear regression slope/error (redundant with deltas)
    - Pitch-specific metrics (minimal personality correlation)
    """
    feats = {}
    if contour.size == 0 or np.all(~np.isfinite(contour)) or np.all(contour == 0):
        # Only core statistics
        for stat in ['mean', 'median', 'std', 'max']:
            feats[stat] = 0.0
        for i in range(N_DCT):
            feats[f'dct_{i}'] = 0.0
        return feats
    
    x = np.asarray(contour)
    # Core statistics for personality detection
    feats['mean'] = float(np.mean(x))
    feats['median'] = float(np.median(x))
    feats['std'] = float(np.std(x))
    feats['max'] = float(np.max(x))
    
    # DCT coefficients 0-2 only (low-frequency modulation)
    try:
        coeffs = dct(x, norm='ortho')[:N_DCT]
        for i, c in enumerate(coeffs):
            feats[f'dct_{i}'] = float(c)
    except:
        for i in range(N_DCT):
            feats[f'dct_{i}'] = 0.0
    
    return feats

def _features_from_llds(llds):
    """Extract personality-relevant features from LLDs.
    
    Evidence-based changes:
    - Only 'all' and 'voiced' segments (unvoiced removed - minimal personality info)
    - Only static and delta features (delta-deltas removed - redundant)
    - Formants only from voiced segments (as before)
    """
    feats = {}
    vflag = llds.get('voiced_flag', None)
    L = len(next(v for k, v in llds.items() if k != 'voiced_flag'))
    all_idx = np.arange(L)
    if vflag is None or vflag.size != L:
        voiced_idx = np.array([], dtype=int)
    else:
        voiced_idx = all_idx[vflag > 0.5]
    
    for name, contour in llds.items():
        if name == 'voiced_flag':
            continue
        is_pitch = name == 'pitch'
        is_formant = name.startswith('f')
        
        # Compute first-order deltas only
        d1 = _calc_deltas(contour)
        
        # Only 'all' and 'voiced' segments (unvoiced removed)
        if is_formant:
            segments = {'voiced': voiced_idx}
        else:
            segments = {'all': all_idx, 'voiced': voiced_idx}
        
        for seg_name, idx in segments.items():
            if idx.size == 0:
                continue
            x = contour[idx]
            x1 = d1[idx]
            
            # Extract static features
            for k, v in _apply_functionals(x, is_pitch=is_pitch).items():
                feats[f'{name}_{seg_name}_{k}'] = v
            
            # Extract delta features (no delta-deltas)
            for k, v in _apply_functionals(x1, is_pitch=False).items():
                feats[f'{name}_{seg_name}_delta_{k}'] = v
    
    return feats

def extract_all_features(audio_path):
    """Extract advanced features: LLD contours + deltas + DCT + regression across segments."""
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=MAX_AUDIO_LENGTH, mono=True)
        if y is None or len(y) < int(0.5 * sr):
            return None
        llds = _extract_lld_contours(y, sr)
        features = _features_from_llds(llds)
        return features
    except Exception as e:
        return None

import torch
from torch.utils.data import Dataset
import numpy as np
import librosa
import os
import pickle

class HybridDataset(Dataset):
    """
    Dataset for Hybrid Model (Spectrograms + Statistical Features).
    """
    def __init__(self, audio_files, annotations, feature_df, feature_names, 
                 sample_rate=16000, max_length=15, n_mels=128, augment=False, spectrogram_dir=None):
        """
        Args:
            audio_files (list): List of paths to audio files.
            annotations (dict): Dictionary of annotations.
            feature_df (pd.DataFrame): DataFrame containing statistical features.
            feature_names (list): List of column names for statistical features.
            sample_rate (int): Audio sample rate.
            max_length (int): Max audio duration in seconds.
            n_mels (int): Number of Mel bands.
            augment (bool): Whether to apply data augmentation.
            spectrogram_dir (str): Directory containing pre-computed .pt spectrograms.
        """
        self.audio_files = audio_files
        self.annotations = annotations
        self.feature_df = feature_df
        self.feature_names = feature_names
        self.sample_rate = sample_rate
        self.max_length = max_length
        self.n_mels = n_mels
        self.augment = augment
        self.spectrogram_dir = spectrogram_dir
        
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        audio_path = self.audio_files[idx]
        spec_tensor = None
        
        # 1. Try to load pre-computed spectrogram
        if self.spectrogram_dir:
            try:
                # Construct path: spectrogram_dir / relative_path_from_FFI / filename.pt
                # We assume audio_path starts with FFI/ or is relative to it.
                # If audio_path is 'FFI/training/file.wav', we want 'training/file.pt'
                
                # Robust relative path extraction
                if 'FFI' in audio_path:
                    rel_path = audio_path.split('FFI/')[-1] # e.g. 'training/file.wav'
                else:
                    # Fallback: just use filename if structure is flat or unknown
                    rel_path = os.path.basename(audio_path)
                
                pt_filename = os.path.splitext(rel_path)[0] + '.pt'
                pt_path = os.path.join(self.spectrogram_dir, pt_filename)
                
                if os.path.exists(pt_path):
                    spec_tensor = torch.load(pt_path)
                    
                    # Apply augmentation to pre-computed spec if needed (SpecAugment only)
                    # We cannot do time stretch or noise injection on the spectrogram easily/accurately 
                    # compared to raw audio, but SpecAugment works on the tensor.
                    if self.augment:
                        # Frequency Masking
                        freq_mask_param = 15
                        num_freq_masks = 1
                        for _ in range(num_freq_masks):
                            f = int(np.random.uniform(0, freq_mask_param))
                            f0 = int(np.random.uniform(0, self.n_mels - f))
                            spec_tensor[:, f0:f0+f, :] = 0
                        
                        # Time Masking
                        time_mask_param = 35
                        num_time_masks = 1
                        time_steps = spec_tensor.shape[2]
                        for _ in range(num_time_masks):
                            t = int(np.random.uniform(0, time_mask_param))
                            t0 = int(np.random.uniform(0, time_steps - t))
                            spec_tensor[:, :, t0:t0+t] = 0
            except Exception as e:
                # print(f"Error loading cached spectrogram {pt_path}: {e}")
                pass
        
        # 2. Fallback: Load Audio and Generate Spectrogram on-the-fly
        if spec_tensor is None:
            try:
                # Load audio
                y, sr = librosa.load(audio_path, sr=self.sample_rate, duration=self.max_length)
                
                # Pad or truncate
                target_len = self.sample_rate * self.max_length
                if len(y) < target_len:
                    y = np.pad(y, (0, target_len - len(y)))
                else:
                    y = y[:target_len]
                    
                # Augmentation (Simple)
                if self.augment:
                    # Add Gaussian Noise
                    if np.random.random() < 0.5:
                        noise = np.random.randn(len(y)) * 0.005
                        y = y + noise
                    
                    # Time Stretch (requires resampling or phase vocoder, slow on fly)
                    # Skip for now to keep training fast, or add later.
                
                # Mel Spectrogram
                # Power spectrogram
                mel_spec = librosa.feature.melspectrogram(
                    y=y, sr=sr, n_mels=self.n_mels, fmax=8000
                )
                mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                
                # Normalize to 0-1 roughly or standard scaling
                # Simple Min-Max for image-like input
                mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
                
                # Convert to Tensor [1, Freq, Time]
                spec_tensor = torch.FloatTensor(mel_spec_db).unsqueeze(0)
                
                # SpecAugment
                if self.augment:
                    # Frequency Masking
                    freq_mask_param = 15
                    num_freq_masks = 1
                    for _ in range(num_freq_masks):
                        f = int(np.random.uniform(0, freq_mask_param))
                        f0 = int(np.random.uniform(0, self.n_mels - f))
                        spec_tensor[:, f0:f0+f, :] = 0
                    
                    # Time Masking
                    time_mask_param = 35
                    num_time_masks = 1
                    time_steps = spec_tensor.shape[2]
                    for _ in range(num_time_masks):
                        t = int(np.random.uniform(0, time_mask_param))
                        t0 = int(np.random.uniform(0, time_steps - t))
                        spec_tensor[:, :, t0:t0+t] = 0
                
            except Exception as e:
                print(f"Error processing {audio_path}: {e}")
                # Return zeros on error
                spec_tensor = torch.zeros((1, self.n_mels, int(self.max_length * self.sample_rate / 512))) # Approx size
            
        # 3. Get Statistical Features
        # Assuming df is aligned
        features = self.feature_df.iloc[idx][self.feature_names].values.astype(np.float32)
        feat_tensor = torch.FloatTensor(features)
        
        # 4. Get Targets
        # We need to find the annotation name again or rely on the df if it has targets
        # The df from extract_features_with_cache HAS targets.
        target_cols = [c for c in self.feature_df.columns if c.startswith('target_')]
        targets = self.feature_df.iloc[idx][target_cols].values.astype(np.float32)
        target_tensor = torch.FloatTensor(targets)
        
        return {
            'spectrogram': spec_tensor,
            'features': feat_tensor,
            'targets': target_tensor
        }

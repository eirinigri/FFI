import os
import torch
import librosa
import numpy as np
from tqdm import tqdm
import argparse
from joblib import Parallel, delayed

# Configuration (Must match training script)
SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = 15
N_MELS = 128

def process_file(audio_path, output_dir):
    """
    Load audio, compute spectrogram, and save as .pt file.
    """
    try:
        # Determine output path
        # Structure: output_dir / relative_path_from_root / filename.pt
        # We assume audio_path is like 'FFI/training/...'
        # Let's just mirror the structure relative to 'FFI' if possible, or just the filename if unique.
        # Safer: maintain relative structure from the base directory provided.
        
        # For simplicity in this script, we will recreate the directory structure inside output_dir
        # relative to the common prefix or just the parent folder name.
        
        # Let's assume the user runs this from the root folder (where FFI is).
        # We want FFI/spectrograms/training/file.pt
        
        rel_path = os.path.relpath(audio_path, start='FFI')
        if rel_path.startswith('..'):
            # Fallback if not inside FFI
            rel_path = os.path.basename(audio_path)
            
        save_path = os.path.join(output_dir, os.path.splitext(rel_path)[0] + '.pt')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        if os.path.exists(save_path):
            return "Skipped"

        # 1. Load Audio
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE, duration=MAX_AUDIO_LENGTH)
        
        # Pad or truncate
        target_len = SAMPLE_RATE * MAX_AUDIO_LENGTH
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        else:
            y = y[:target_len]
            
        # 2. Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=N_MELS, fmax=8000
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize (Min-Max)
        mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
        
        # Convert to Tensor [1, Freq, Time]
        spec_tensor = torch.FloatTensor(mel_spec_db).unsqueeze(0)
        
        # 3. Save
        torch.save(spec_tensor, save_path)
        return "Saved"
        
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return "Error"

def collect_audio_files(base_dir):
    audio_files = []
    supported_ext = ('.wav', '.mp4')
    for root, _, files in os.walk(base_dir):
        for filename in sorted(files):
            if filename.lower().endswith(supported_ext):
                audio_files.append(os.path.join(root, filename))
    return audio_files

def main():
    parser = argparse.ArgumentParser(description="Pre-compute spectrograms for fast training")
    parser.add_argument("--data_dir", type=str, default="FFI", help="Base directory containing training/validation folders")
    parser.add_argument("--output_dir", type=str, default="FFI/spectrograms", help="Directory to save .pt files")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    args = parser.parse_args()
    
    print(f"Scanning {args.data_dir} for audio files...")
    
    # Collect all files
    train_files = collect_audio_files(os.path.join(args.data_dir, 'training'))
    val_files = collect_audio_files(os.path.join(args.data_dir, 'validation'))
    test_files = collect_audio_files(os.path.join(args.data_dir, 'testing'))
    
    all_files = train_files + val_files + test_files
    print(f"Found {len(all_files)} audio files.")
    
    print(f"Pre-computing spectrograms to {args.output_dir}...")
    
    # Parallel processing
    results = Parallel(n_jobs=args.workers)(
        delayed(process_file)(f, args.output_dir) 
        for f in tqdm(all_files, desc="Converting")
    )
    
    print("Done!")

if __name__ == "__main__":
    main()

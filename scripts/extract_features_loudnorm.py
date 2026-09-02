"""
Extract eGeMAPS features from loudness-normalized WAV files.
Works with both the original split layout (training/validation/testing)
and the leakage-controlled layout (train/validation/test/cp-calibration).
"""

import os
import pickle
import argparse
import opensmile
import pandas as pd
from tqdm import tqdm

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


def load_all_annotations(annotation_dir):
    """Load all annotation pkl files and merge into one dict per trait."""
    merged = {t: {} for t in TRAITS}
    annotation_files = [
        os.path.join(annotation_dir, 'training', 'annotation_training.pkl'),
        os.path.join(annotation_dir, 'validation', 'annotation_validation.pkl'),
        os.path.join(annotation_dir, 'testing', 'annotation_test.pkl'),
    ]
    for fpath in annotation_files:
        if not os.path.exists(fpath):
            print(f"[WARN] Annotation file not found: {fpath}")
            continue
        with open(fpath, 'rb') as f:
            anno = pickle.load(f, encoding='latin1')
        for trait in TRAITS:
            merged[trait].update(anno[trait])
    total = len(merged[TRAITS[0]])
    print(f"[INFO] Loaded annotations for {total} clips from {len(annotation_files)} files")
    return merged


def main():
    parser = argparse.ArgumentParser(description="Extract eGeMAPS features from loudness-normalized WAVs")
    parser.add_argument("--data_dir", required=True, help="Root directory with WAV files in split subdirectories")
    parser.add_argument("--annotation_dir", default="data/splits", help="Directory containing original annotation pkl files")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--cache_dir", default=None, help="Optional cache directory for extracted features")
    args = parser.parse_args()

    # Initialize OpenSMILE
    print("[INFO] Initializing OpenSMILE with eGeMAPSv02...")
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )

    # Load annotations
    annotations = load_all_annotations(args.annotation_dir)

    # Find all split subdirectories
    split_dirs = [d for d in sorted(os.listdir(args.data_dir))
                  if os.path.isdir(os.path.join(args.data_dir, d))]
    print(f"[INFO] Found split directories: {split_dirs}")

    # Setup cache
    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)

    data = []
    missing_annotations = 0

    for split_name in split_dirs:
        split_path = os.path.join(args.data_dir, split_name)
        wav_files = sorted([f for f in os.listdir(split_path) if f.endswith('.wav')])
        print(f"[INFO] Processing {split_name}: {len(wav_files)} WAV files")

        cache_split_dir = None
        if args.cache_dir:
            cache_split_dir = os.path.join(args.cache_dir, split_name)
            os.makedirs(cache_split_dir, exist_ok=True)

        for wav_file in tqdm(wav_files, desc=f"  {split_name}"):
            mp4_name = wav_file.replace('.wav', '.mp4')

            # Check annotation exists
            if mp4_name not in annotations[TRAITS[0]]:
                missing_annotations += 1
                continue

            # Check cache
            features = None
            cache_path = None
            if cache_split_dir:
                cache_path = os.path.join(cache_split_dir, wav_file.replace('.wav', '.pkl'))
                if os.path.exists(cache_path):
                    try:
                        with open(cache_path, 'rb') as f:
                            features = pickle.load(f)
                    except Exception:
                        features = None

            # Extract if not cached
            if features is None:
                wav_path = os.path.join(split_path, wav_file)
                try:
                    result = smile.process_file(wav_path)
                    features = result.iloc[0].to_dict()
                except Exception as e:
                    print(f"[ERROR] {wav_file}: {e}")
                    continue

                # Save to cache
                if cache_path:
                    with open(cache_path, 'wb') as f:
                        pickle.dump(features, f)

            # Add metadata and targets
            features['file'] = wav_file
            features['split'] = split_name
            for trait in TRAITS:
                features[f'target_{trait}'] = annotations[trait][mp4_name]

            data.append(features)

    print(f"\n[INFO] Total extracted: {len(data)}")
    if missing_annotations > 0:
        print(f"[WARN] Missing annotations: {missing_annotations}")

    # Save
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df.to_csv(args.output, index=False)
    n_features = len(df.columns) - len(TRAITS) - 2  # minus file, split, targets
    print(f"[OK] Saved {len(df)} samples × {n_features} features to {args.output}")


if __name__ == "__main__":
    main()

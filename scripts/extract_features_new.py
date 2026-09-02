"""
Feature Generation Script for data_new
Combines the split manifest, cached opensmile features, and original annotations.
"""

import os
import pickle
import argparse
import pandas as pd
from tqdm import tqdm

TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


def load_annotations(filepath):
    """Load annotation file."""
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f, encoding='latin1')
    except Exception as e:
        print(f"[ERROR] Loading {filepath}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Extract features for the new dataset split using manifest and cache")
    parser.add_argument("--data_dir", type=str, default="data_new", help="Directory containing the new splits and manifest")
    parser.add_argument("--output", type=str, default="data/processed/features.csv", help="Output CSV file path")
    parser.add_argument("--cache_dir", type=str, default="data/cache/feature_cache", help="Directory containing cached features")
    parser.add_argument("--original_splits_dir", type=str, default="data/splits", help="Directory containing original splits and annotations")
    args = parser.parse_args()

    manifest_path = os.path.join(args.data_dir, "split_manifest.csv")
    if not os.path.exists(manifest_path):
        print(f"[ERROR] Manifest file not found: {manifest_path}")
        return

    print(f"[INFO] Loading split manifest from {manifest_path}...")
    manifest = pd.read_csv(manifest_path)
    print(f"[INFO] Manifest loaded: {len(manifest)} rows.")

    # Load annotations
    print("[INFO] Loading original annotations...")
    train_annotations = load_annotations(os.path.join(args.original_splits_dir, 'training', 'annotation_training.pkl'))
    val_annotations = load_annotations(os.path.join(args.original_splits_dir, 'validation', 'annotation_validation.pkl'))
    test_annotations = load_annotations(os.path.join(args.original_splits_dir, 'testing', 'annotation_test.pkl'))

    if train_annotations is None or val_annotations is None or test_annotations is None:
        print("[ERROR] Failed to load original annotations!")
        return

    annotations_list = [train_annotations, val_annotations, test_annotations]

    data = []
    missing_cache = 0
    missing_annotations = 0

    print("[INFO] Merging cached features and annotations...")
    for _, row in tqdm(manifest.iterrows(), total=len(manifest), desc="Processing clips"):
        clip_stem = row['clip_stem']
        target_split = row['split']
        pkl_name = clip_stem.replace('.wav', '.pkl')
        mp4_name = clip_stem.replace('.wav', '.mp4')

        # 1. Find the cached feature file
        cached_path = None
        for orig_split in ['training', 'validation', 'testing']:
            test_path = os.path.join(args.cache_dir, orig_split, pkl_name)
            if os.path.exists(test_path):
                cached_path = test_path
                break

        if cached_path is None:
            missing_cache += 1
            continue

        # 2. Find the targets in the annotations
        targets = {}
        found_anno = False
        for anno in annotations_list:
            if mp4_name in anno['openness']:
                found_anno = True
                for trait in TRAITS:
                    targets[f'target_{trait}'] = anno[trait][mp4_name]
                break

        if not found_anno:
            missing_annotations += 1
            continue

        # 3. Load the features
        try:
            with open(cached_path, 'rb') as f:
                features = pickle.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load {cached_path}: {e}")
            continue

        # 4. Add metadata and targets
        features['file'] = clip_stem
        features['split'] = target_split
        for k, v in targets.items():
            features[k] = v

        data.append(features)

    print(f"[INFO] Processing complete.")
    print(f"[INFO] Total processed: {len(data)}")
    if missing_cache > 0:
        print(f"[WARN] Missing cached features for {missing_cache} files.")
    if missing_annotations > 0:
        print(f"[WARN] Missing annotations for {missing_annotations} files.")

    if not data:
        print("[ERROR] No data collected. Aborting.")
        return

    # Create output directory and save
    df_all = pd.DataFrame(data)
    output_path = args.output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_all.to_csv(output_path, index=False)
    print(f"[OK] Saved merged features to {output_path}")
    print(f"[INFO] Total samples: {len(df_all)}, Features: {len(df_all.columns) - len(TRAITS) - 2}")


if __name__ == "__main__":
    main()

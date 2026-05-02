"""
Feature Extraction using OpenSMILE eGeMAPS
Extracts 88 functional features per audio file for personality recognition.
"""

import os
import pickle
import argparse
import opensmile
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed

# Personality traits
TRAITS = ['openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism']


def load_annotations(filepath):
    """Load annotation file."""
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f, encoding='latin1')
    except Exception as e:
        print(f"[ERROR] Loading {filepath}: {e}")
        return None


def get_annotation_name(media_path, annotations):
    """Find the matching annotation name for a file."""
    base_name = os.path.basename(media_path)
    wav_name = base_name.replace('.mp4', '.wav') if base_name.endswith('.mp4') else base_name
    mp4_name = base_name.replace('.wav', '.mp4') if base_name.endswith('.wav') else base_name
    
    for name in [base_name, wav_name, mp4_name]:
        if all(name in annotations[trait] for trait in TRAITS):
            return name
    return None


def extract_features_single(audio_path, smile):
    """Extract eGeMAPS features from a single audio file."""
    try:
        features = smile.process_file(audio_path)
        return features.iloc[0].to_dict()
    except Exception as e:
        print(f"[ERROR] Processing {audio_path}: {e}")
        return None


def collect_audio_files(base_dir, max_files=None):
    """Collect all audio file paths."""
    audio_files = []
    supported_ext = ('.wav',)

    for root, _, files in os.walk(base_dir):
        for filename in sorted(files):
            if not filename.lower().endswith(supported_ext):
                continue
            file_path = os.path.join(root, filename)
            audio_files.append(file_path)
            if max_files and len(audio_files) >= max_files:
                return audio_files[:max_files]

    return audio_files


def extract_all_features(data_dir, split, annotations, smile, limit=None, cache_dir=None):
    """Extract features for all files in a split with caching support."""
    split_dir = os.path.join(data_dir, split)
    audio_files = collect_audio_files(split_dir, max_files=limit)
    
    # Setup cache directory
    if cache_dir is not None:
        split_cache_dir = os.path.join(cache_dir, split)
        os.makedirs(split_cache_dir, exist_ok=True)
    
    print(f"[INFO] Extracting features from {len(audio_files)} files in {split}...")
    
    data = []
    cached_count = 0
    
    for audio_path in tqdm(audio_files, desc=f"Processing {split}"):
        # Get annotation name
        annotation_name = get_annotation_name(audio_path, annotations)
        if annotation_name is None:
            continue
        
        file_basename = os.path.basename(audio_path)
        
        # Check cache first
        if cache_dir is not None:
            cache_path = os.path.join(split_cache_dir, file_basename.replace('.wav', '.pkl'))
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, 'rb') as f:
                        features = pickle.load(f)
                    cached_count += 1
                except:
                    features = None
            else:
                features = None
                
            # Extract if not cached
            if features is None:
                features = extract_features_single(audio_path, smile)
                if features is not None:
                    # Save to cache
                    with open(cache_path, 'wb') as f:
                        pickle.dump(features, f)
        else:
            # No caching
            features = extract_features_single(audio_path, smile)
        
        if features is None:
            continue
        
        # Add metadata
        features['file'] = file_basename
        features['split'] = split
        
        # Add targets
        for trait in TRAITS:
            features[f'target_{trait}'] = annotations[trait][annotation_name]
        
        data.append(features)
    
    if cached_count > 0:
        print(f"[INFO] Used {cached_count} cached features, extracted {len(data) - cached_count} new")
    
    return pd.DataFrame(data)


def main():
    parser = argparse.ArgumentParser(description="Extract eGeMAPS features using OpenSMILE")
    parser.add_argument("--data_dir", type=str, default="data/splits", help="Base directory containing training/validation/testing folders")
    parser.add_argument("--output", type=str, default="data/processed/features.csv", help="Output CSV file path")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of files per split (for testing)")
    parser.add_argument("--cache_dir", type=str, default="data/cache/feature_cache", help="Directory to cache extracted features")
    args = parser.parse_args()
    
    # Setup cache directory
    cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[INFO] Using feature cache: {cache_dir}")
    
    # Initialize OpenSMILE with eGeMAPS
    print("[INFO] Initializing OpenSMILE with eGeMAPSv02...")
    smile = opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
    )
    
    # Load annotations
    print("[INFO] Loading annotations...")
    train_annotations = load_annotations(os.path.join(args.data_dir, 'training', 'annotation_training.pkl'))
    val_annotations = load_annotations(os.path.join(args.data_dir, 'validation', 'annotation_validation.pkl'))
    test_annotations = load_annotations(os.path.join(args.data_dir, 'testing', 'annotation_test.pkl'))
    
    if train_annotations is None or val_annotations is None:
        print("[ERROR] Failed to load training/validation annotations!")
        return
    
    # Extract features for each split
    dfs = []
    
    df_train = extract_all_features(args.data_dir, 'training', train_annotations, smile, limit=args.limit, cache_dir=cache_dir)
    dfs.append(df_train)
    print(f"[OK] Extracted {len(df_train)} training samples")
    
    df_val = extract_all_features(args.data_dir, 'validation', val_annotations, smile, limit=args.limit, cache_dir=cache_dir)
    dfs.append(df_val)
    print(f"[OK] Extracted {len(df_val)} validation samples")
    
    # Testing split (optional - may not have annotations)
    if test_annotations is not None:
        df_test = extract_all_features(args.data_dir, 'testing', test_annotations, smile, limit=args.limit, cache_dir=cache_dir)
        dfs.append(df_test)
        print(f"[OK] Extracted {len(df_test)} testing samples")
    else:
        print("[WARN] Testing annotations not found, skipping testing split")
    
    # Combine and save
    df_all = pd.concat(dfs, ignore_index=True)
    output_path = args.output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_all.to_csv(output_path, index=False)
    print(f"[OK] Saved features to {output_path}")
    print(f"[INFO] Total samples: {len(df_all)}, Features: {len(df_all.columns) - len(TRAITS) - 2}")


if __name__ == "__main__":
    main()

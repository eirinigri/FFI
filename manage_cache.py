"""
Feature Cache Management Utility
Manage cached audio features for faster training iterations
"""

import os
import pickle
import argparse
from datetime import datetime
import hashlib


def get_cache_info():
    """Get information about cached features."""
    cache_dir = './feature_cache'
    
    if not os.path.exists(cache_dir):
        print(f"[INFO] Cache directory does not exist: {cache_dir}")
        return
    
    cache_files = [f for f in os.listdir(cache_dir) if f.endswith('.pkl')]
    
    if not cache_files:
        print(f"[INFO] No cache files found in: {cache_dir}")
        return
    
    print(f"\n{'=' * 70}")
    print("FEATURE CACHE INFORMATION")
    print(f"{'=' * 70}")
    print(f"Cache directory: {cache_dir}")
    print(f"Total cache files: {len(cache_files)}\n")
    
    total_size = 0
    
    for cache_file in sorted(cache_files):
        cache_path = os.path.join(cache_dir, cache_file)
        file_size = os.path.getsize(cache_path)
        total_size += file_size
        
        # Get modification time
        mod_time = datetime.fromtimestamp(os.path.getmtime(cache_path))
        
        # Try to load and get sample count
        try:
            with open(cache_path, 'rb') as f:
                df = pickle.load(f)
            sample_count = len(df)
            feature_count = len([col for col in df.columns if not col.startswith('target_')])
        except:
            sample_count = "Unknown"
            feature_count = "Unknown"
        
        print(f"File: {cache_file}")
        print(f"  Size: {file_size / (1024*1024):.2f} MB")
        print(f"  Modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"  Samples: {sample_count}")
        print(f"  Features: {feature_count}")
        print()
    
    print(f"Total cache size: {total_size / (1024*1024):.2f} MB")
    print(f"{'=' * 70}")


def clear_cache():
    """Clear all cached features."""
    cache_dir = './feature_cache'
    
    if not os.path.exists(cache_dir):
        print(f"[INFO] Cache directory does not exist: {cache_dir}")
        return
    
    cache_files = [f for f in os.listdir(cache_dir) if f.endswith('.pkl')]
    
    if not cache_files:
        print(f"[INFO] No cache files to clear in: {cache_dir}")
        return
    
    print(f"[INFO] Clearing {len(cache_files)} cache files...")
    
    for cache_file in cache_files:
        cache_path = os.path.join(cache_dir, cache_file)
        try:
            os.remove(cache_path)
            print(f"  ✓ Removed: {cache_file}")
        except Exception as e:
            print(f"  ✗ Failed to remove {cache_file}: {e}")
    
    # Remove cache directory if empty
    try:
        os.rmdir(cache_dir)
        print(f"[INFO] Removed empty cache directory: {cache_dir}")
    except:
        pass
    
    print(f"[OK] Cache cleared successfully")


def validate_cache():
    """Validate cached feature files."""
    cache_dir = './feature_cache'
    
    if not os.path.exists(cache_dir):
        print(f"[INFO] Cache directory does not exist: {cache_dir}")
        return
    
    cache_files = [f for f in os.listdir(cache_dir) if f.endswith('.pkl')]
    
    if not cache_files:
        print(f"[INFO] No cache files to validate in: {cache_dir}")
        return
    
    print(f"\n{'=' * 70}")
    print("CACHE VALIDATION")
    print(f"{'=' * 70}")
    
    valid_files = 0
    invalid_files = 0
    
    for cache_file in sorted(cache_files):
        cache_path = os.path.join(cache_dir, cache_file)
        print(f"Validating: {cache_file}")
        
        try:
            with open(cache_path, 'rb') as f:
                df = pickle.load(f)
            
            # Check if it's a valid DataFrame
            if not hasattr(df, 'columns'):
                raise ValueError("Not a valid DataFrame")
            
            # Check for required columns
            feature_cols = [col for col in df.columns if not col.startswith('target_')]
            target_cols = [col for col in df.columns if col.startswith('target_')]
            
            if len(feature_cols) == 0:
                raise ValueError("No feature columns found")
            
            if len(target_cols) == 0:
                raise ValueError("No target columns found")
            
            # Check for NaN values
            if df.isnull().any().any():
                raise ValueError("Contains NaN values")
            
            print(f"  ✓ Valid ({len(df)} samples, {len(feature_cols)} features)")
            valid_files += 1
            
        except Exception as e:
            print(f"  ✗ Invalid: {e}")
            invalid_files += 1
    
    print(f"\n{'=' * 70}")
    print(f"Validation complete:")
    print(f"  Valid files: {valid_files}")
    print(f"  Invalid files: {invalid_files}")
    print(f"{'=' * 70}")


def create_cache_summary():
    """Create a summary of cache contents."""
    cache_dir = './feature_cache'
    
    if not os.path.exists(cache_dir):
        print(f"[INFO] Cache directory does not exist: {cache_dir}")
        return
    
    cache_files = [f for f in os.listdir(cache_dir) if f.endswith('.pkl')]
    
    if not cache_files:
        print(f"[INFO] No cache files found in: {cache_dir}")
        return
    
    summary = {
        'cache_directory': cache_dir,
        'total_files': len(cache_files),
        'files': []
    }
    
    for cache_file in sorted(cache_files):
        cache_path = os.path.join(cache_dir, cache_file)
        
        try:
            with open(cache_path, 'rb') as f:
                df = pickle.load(f)
            
            file_info = {
                'filename': cache_file,
                'size_mb': os.path.getsize(cache_path) / (1024*1024),
                'samples': len(df),
                'features': len([col for col in df.columns if not col.startswith('target_')]),
                'targets': len([col for col in df.columns if col.startswith('target_')]),
                'modified': datetime.fromtimestamp(os.path.getmtime(cache_path)).isoformat()
            }
            
        except Exception as e:
            file_info = {
                'filename': cache_file,
                'size_mb': os.path.getsize(cache_path) / (1024*1024),
                'error': str(e),
                'modified': datetime.fromtimestamp(os.path.getmtime(cache_path)).isoformat()
            }
        
        summary['files'].append(file_info)
    
    # Save summary
    summary_path = os.path.join(cache_dir, 'cache_summary.json')
    import json
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"[OK] Cache summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Manage feature cache for personality recognition")
    parser.add_argument('action', choices=['info', 'clear', 'validate', 'summary'], 
                       help='Action to perform')
    
    args = parser.parse_args()
    
    if args.action == 'info':
        get_cache_info()
    elif args.action == 'clear':
        confirm = input("Are you sure you want to clear all cached features? (y/N): ")
        if confirm.lower() in ['y', 'yes']:
            clear_cache()
        else:
            print("[INFO] Cache clear cancelled")
    elif args.action == 'validate':
        validate_cache()
    elif args.action == 'summary':
        create_cache_summary()


if __name__ == "__main__":
    main()

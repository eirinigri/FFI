import os
import shutil
from pathlib import Path

# Paths
SOURCE_CACHE = Path("data/cache/feature_cache_original_loudnorm")
TARGET_CACHE = Path("data/cache/feature_cache_video_disjoint_loudnorm")
DATA_NEW_LOUDNORM = Path("data_new_loudnorm")

def main():
    print("[INFO] Setting up video-disjoint loudnorm cache from official split cache...")
    
    # 1. Build a map of filename -> source pkl path
    flat_cache = {}
    for pkl_path in SOURCE_CACHE.rglob("*.pkl"):
        flat_cache[pkl_path.name] = pkl_path
    
    print(f"[INFO] Found {len(flat_cache)} cached .pkl files in source cache")
    
    # 2. Iterate over the video-disjoint files and populate target cache
    copied_count = 0
    total_count = 0
    
    for split_dir in DATA_NEW_LOUDNORM.iterdir():
        if not split_dir.is_dir():
            continue
        
        split_name = split_dir.name
        target_split_dir = TARGET_CACHE / split_name
        target_split_dir.mkdir(parents=True, exist_ok=True)
        
        for wav_file in split_dir.glob("*.wav"):
            total_count += 1
            pkl_name = wav_file.with_suffix(".pkl").name
            
            if pkl_name in flat_cache:
                src_path = flat_cache[pkl_name]
                dst_path = target_split_dir / pkl_name
                
                if not dst_path.exists():
                    shutil.copy2(src_path, dst_path)
                    copied_count += 1
                    
    print(f"[OK] Mapped {copied_count} files to {TARGET_CACHE} (Total new WAVs: {total_count})")

if __name__ == "__main__":
    main()

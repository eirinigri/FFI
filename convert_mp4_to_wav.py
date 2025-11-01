"""
MP4 to WAV Converter
Converts all MP4 files in the dataset to WAV format to save disk space.
WAV files contain only audio data, significantly reducing file size compared to video files.
"""

import os
import glob
import subprocess
from tqdm import tqdm
from pathlib import Path

# Settings
BASE_DIR = '../First impressions v2'
SAMPLE_RATE = 16000

def convert_mp4_to_wav(mp4_path, wav_path):
    """Convert a single MP4 file to WAV format using ffmpeg."""
    try:
        # Remove existing WAV file if present
        if os.path.exists(wav_path):
            print(f"[SKIP] WAV already exists: {wav_path}")
            return True
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(wav_path), exist_ok=True)
        
        # FFmpeg command to extract audio
        command = [
            'ffmpeg', '-i', mp4_path, '-vn',
            '-acodec', 'pcm_s16le', '-ar', str(SAMPLE_RATE),
            '-ac', '1', '-y', wav_path
        ]
        
        # Run conversion
        result = subprocess.run(
            command, 
            stdout=subprocess.DEVNULL, 
            stderr=subprocess.DEVNULL, 
            timeout=60
        )
        
        # Verify conversion succeeded
        if result.returncode == 0 and os.path.exists(wav_path):
            if os.path.getsize(wav_path) > 1000:
                return True
        
        return False
        
    except Exception as e:
        print(f"[ERROR] Converting {mp4_path}: {e}")
        return False


def find_all_mp4_files(base_dir):
    """Recursively find all MP4 files in the directory."""
    mp4_files = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith('.mp4'):
                mp4_files.append(os.path.join(root, file))
    return mp4_files


def convert_all_mp4_to_wav(base_dir, delete_mp4=False):
    """Convert all MP4 files to WAV format."""
    print("=" * 70)
    print("MP4 TO WAV CONVERTER")
    print("=" * 70)
    
    # Find all MP4 files
    print(f"\n[INFO] Searching for MP4 files in: {base_dir}")
    mp4_files = find_all_mp4_files(base_dir)
    
    if not mp4_files:
        print("[WARNING] No MP4 files found!")
        return
    
    print(f"[OK] Found {len(mp4_files)} MP4 files\n")
    
    # Calculate total size
    total_size_mb = sum(os.path.getsize(f) for f in mp4_files) / (1024 * 1024)
    print(f"[INFO] Total MP4 size: {total_size_mb:.2f} MB")
    
    if delete_mp4:
        print("[WARNING] MP4 files will be DELETED after conversion!")
        print("[INFO] Press Ctrl+C within 5 seconds to cancel...")
        import time
        try:
            time.sleep(5)
        except KeyboardInterrupt:
            print("\n[CANCELLED] Conversion cancelled by user")
            return
    
    # Convert files
    print(f"\n[INFO] Starting conversion...")
    successful = 0
    failed = 0
    skipped = 0
    
    for mp4_path in tqdm(mp4_files, desc="Converting"):
        # Generate WAV path (same location, different extension)
        wav_path = mp4_path.rsplit('.', 1)[0] + '.wav'
        
        # Check if already exists
        if os.path.exists(wav_path):
            skipped += 1
            continue
        
        # Convert
        if convert_mp4_to_wav(mp4_path, wav_path):
            successful += 1
            
            # Delete MP4 if requested
            if delete_mp4:
                try:
                    os.remove(mp4_path)
                except Exception as e:
                    print(f"[ERROR] Could not delete {mp4_path}: {e}")
        else:
            failed += 1
    
    # Calculate WAV size
    wav_files = find_all_wav_files(base_dir)
    wav_size_mb = sum(os.path.getsize(f) for f in wav_files) / (1024 * 1024)
    
    # Print summary
    print("\n" + "=" * 70)
    print("CONVERSION SUMMARY")
    print("=" * 70)
    print(f"Total MP4 files:     {len(mp4_files)}")
    print(f"Successfully converted: {successful}")
    print(f"Already existed:     {skipped}")
    print(f"Failed:              {failed}")
    print(f"\nOriginal MP4 size:   {total_size_mb:.2f} MB")
    print(f"New WAV size:        {wav_size_mb:.2f} MB")
    print(f"Space saved:         {total_size_mb - wav_size_mb:.2f} MB ({((total_size_mb - wav_size_mb) / total_size_mb * 100):.1f}%)")
    
    if delete_mp4:
        print(f"\n[OK] MP4 files have been deleted")
    else:
        print(f"\n[INFO] MP4 files are still present")
        print(f"[INFO] To delete MP4 files, run: python convert_mp4_to_wav.py --delete")
    
    print("=" * 70)


def find_all_wav_files(base_dir):
    """Recursively find all WAV files in the directory."""
    wav_files = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith('.wav'):
                wav_files.append(os.path.join(root, file))
    return wav_files


def main():
    """Main function."""
    import sys
    
    # Check for delete flag
    delete_mp4 = '--delete' in sys.argv or '-d' in sys.argv
    
    # Run conversion
    convert_all_mp4_to_wav(BASE_DIR, delete_mp4=delete_mp4)
    
    print("\n[SUCCESS] Conversion complete!")
    print("\nNEXT STEPS:")
    print("1. Verify the WAV files work correctly with your scripts")
    print("2. If everything works, run with --delete flag to remove MP4 files:")
    print("   python convert_mp4_to_wav.py --delete")


if __name__ == "__main__":
    main()

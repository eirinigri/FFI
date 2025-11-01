#!/bin/bash

# Installation script for personality recognition project

echo "================================================"
echo "Installing Dependencies for Personality Model"
echo "================================================"

# Method 1: Try with virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

echo "Activating virtual environment..."
source venv/bin/activate

echo ""
echo "Upgrading pip..."
pip install --upgrade pip

echo ""
echo "Installing packages (this may take a few minutes)..."
pip install --no-cache-dir numpy pandas scikit-learn
pip install --no-cache-dir librosa soundfile scipy
pip install --no-cache-dir moviepy imageio imageio-ffmpeg
pip install --no-cache-dir matplotlib seaborn
pip install --no-cache-dir tqdm

echo ""
echo "================================================"
echo "Testing installation..."
echo "================================================"

python3 << 'PYTHON_TEST'
import sys
try:
    import numpy
    print("✓ numpy")
    import pandas
    print("✓ pandas")
    import sklearn
    print("✓ scikit-learn")
    import librosa
    print("✓ librosa")
    import moviepy.editor
    print("✓ moviepy")
    import tqdm
    print("✓ tqdm")
    import matplotlib
    print("✓ matplotlib")
    import seaborn
    print("✓ seaborn")
    print("\n✓ All libraries installed successfully!")
except ImportError as e:
    print(f"\n❌ Error: {e}")
    print("\nSome libraries failed to install.")
    sys.exit(1)
PYTHON_TEST

if [ $? -eq 0 ]; then
    echo ""
    echo "================================================"
    echo "SUCCESS! You can now run:"
    echo "  source venv/bin/activate"
    echo "  python train_personality_model.py"
    echo "================================================"
else
    echo ""
    echo "================================================"
    echo "Installation failed. Try manual method:"
    echo "  pip3 install --break-system-packages numpy pandas scikit-learn librosa moviepy tqdm matplotlib seaborn"
    echo "================================================"
fi


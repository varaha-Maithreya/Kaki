#!/bin/bash

# Jasmine 2.0 Dataset Download Script
# Run: bash download_datasets.sh

echo "=== Jasmine 2.0 Dataset Downloads ==="

# Create data directory
mkdir -p data

# ============================================
# 1. CSM Model Files (via HuggingFace CLI)
# ============================================
echo "[1/7] Downloading CSM-1B model..."
huggingface-cli download sesame/csm-1b --local-dir data/csm-1b

echo "[2/7] Downloading Qwen2.5-1.5B..."
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir data/qwen-2.5-1.5b

# ============================================
# 2. MELD (Emotion) - Already downloaded if MELD.Raw.tar.gz exists
# ============================================
if [ -f "data/MELD.Raw.tar.gz" ]; then
    echo "[3/7] Extracting MELD..."
    tar -xzf data/MELD.Raw.tar.gz -C data/
else
    echo "[3/7] Downloading MELD..."
    wget -O data/MELD.Raw.tar.gz https://affectivetms.s3.us-east-1.amazonaws.com/meld/MELD.tar.gz
    tar -xzf data/MELD.Raw.tar.gz -C data/
fi

# ============================================
# 3. Common Voice Telugu - Already downloaded
# ============================================
if [ -f "data/cv-corpus-24.0-2025-12-05-te.tar.gz" ]; then
    echo "[4/7] Extracting Common Voice Telugu..."
    tar -xzf data/cv-corpus-24.0-2025-12-05-te.tar.gz -C data/
fi

# ============================================
# 4. IEMOCAP (requires registration)
# ============================================
echo "[5/7] IEMOCAP - Manual download required"
echo "  1. Go to: https://speech.ee.ic.ac.uk/"
echo "  2. Register for access"
echo "  3. Download: iemocap_release.tar.gz"
echo "  4. Place in data/ directory"

# ============================================
# 5. PodcastFillers (via Python)
# ============================================
echo "[6/7] Downloading PodcastFillers via Python..."
python3 -c "
from datasets import load_dataset
import os

os.makedirs('data/podcast_fillers', exist_ok=True)

# Load dataset (metadata only, not audio files)
print('Loading podcast_fillers dataset...')
ds = load_dataset('ylacombe/podcast_fillers')
print(f'Splits: {ds}')
ds.save_to_disk('data/podcast_fillers')
print('PodcastFillers metadata saved!')
print('Note: Audio files need separate download (CC licensed)')
"

# ============================================
# 6. Process MELD for emotion training
# ============================================
echo "[7/7] Processing MELD for emotion training..."
python3 -c "
import pandas as pd
import os

os.makedirs('data/emotion_training', exist_ok=True)

# Load MELD emotion CSVs
for split in ['train', 'dev', 'test']:
    fname = f'data/{split}_sent_emo.csv'
    if os.path.exists(fname):
        df = pd.read_csv(fname)
        print(f'{split}: {len(df)} utterances')
        print(f'  Emotions: {df.Emotion.value_counts().to_dict()}')
"

echo ""
echo "=== Download Complete ==="
echo "Models: data/csm-1b, data/qwen-2.5-1.5b"
echo "MELD: data/MELD/"
echo "Telugu: data/cv-corpus-24.0-2025-12-05-te/"
echo "PodcastFillers: data/podcast_fillers/"
echo "IEMOCAP: Manual (requires registration)"

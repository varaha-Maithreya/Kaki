"""
Script to download and prepare podcast filler data for CSM fine-tuning
"""

from datasets import load_dataset
import os
import json

# ============================================
# 1. Download English Podcast Fillers
# ============================================
def download_english_fillers():
    print("Downloading English Podcast Fillers dataset...")
    
    # Full dataset (199 podcasts, 145h)
    # Note: Audio needs to be downloaded separately (CC licensed)
    ds = load_dataset("ylacombe/podcast_fillers")
    print(f"Train: {len(ds['train'])} samples")
    print(f"Validation: {len(ds['validation'])} samples")  
    print(f"Test: {len(ds['test'])} samples")
    
    # Save metadata
    ds.save_to_disk("data/podcast_fillers")
    print("Saved to data/podcast_fillers/")
    
    return ds

# ============================================
# 2. Download Telugu Data
# ============================================
def download_telugu_datasets():
    print("\nDownloading Telugu datasets...")
    
    # Common Voice (you already have this locally)
    print("Common Voice Telugu already in data/")
    
    # Try InfoBayAI sample (requires login)
    try:
        ds = load_dataset("InfoBayAI/Audio_Podcast_Telugu", split="train[:100]")
        ds.save_to_disk("data/telugu_podcast_sample")
        print("Downloaded InfoBayAI sample")
    except Exception as e:
        print(f"InfoBayAI requires login: {e}")

# ============================================
# 3. Extract filler segments for CSM training
# ============================================
def extract_filler_segments():
    """
    Extract audio segments containing fillers for fine-tuning.
    The dataset contains timestamps for:
    - uh, um (fillers)
    - breath, laugh, music (non-verbal)
    """
    print("\nExtracting filler segments...")
    
    # Load dataset
    ds = load_dataset("ylacombe/podcast_fillers", split="train")
    
    # Filter for filler events
    fillers = [ex for ex in ds if ex.get('event_label') in ['uh', 'um']]
    print(f"Found {len(fillers)} filler segments")
    
    # Save filler metadata
    with open("data/filler_segments.json", "w") as f:
        json.dump(fillers[:100], f, indent=2)  # First 100 for now
    
    return fillers

# ============================================
# 4. Auto-annotate new podcasts (Whisper)
# ============================================
def transcribe_with_whisper(audio_path: str, output_path: str):
    """
    Use Whisper to transcribe new podcast audio
    """
    import whisper
    
    print(f"Transcribing {audio_path} with Whisper...")
    model = whisper.load_model("large-v3")
    result = model.transcribe(audio_path)
    
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    
    print(f"Saved to {output_path}")
    return result

# ============================================
# 5. Detect fillers in transcription
# ============================================
def detect_fillers_in_text(text: str):
    """
    Simple rule-based filler detection
    For better results: use trained filler detection model
    """
    import re
    
    filler_patterns = [
        r'\buh+\b',
        r'\bum+\b', 
        r'\by\'know\b',
        r'\blike,\b',
        r'\bi mean\b',
        r'\bso,\b',
    ]
    
    fillers = []
    for pattern in filler_patterns:
        matches = re.finditer(pattern, text, re.IGNORECASE)
        for m in matches:
            fillers.append({
                "text": m.group(),
                "start": m.start(),
                "end": m.end()
            })
    
    return fillers

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    # Download English fillers
    download_english_fillers()
    
    # Download Telugu
    download_telugu_datasets()
    
    # Extract filler segments
    extract_filler_segments()
    
    print("\n=== Download Complete ===")
    print("English fillers: data/podcast_fillers/")
    print("Filler segments: data/filler_segments.json")
    print("Telugu: Use Common Voice in data/")

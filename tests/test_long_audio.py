import os
import sys
import json
import torch
import time

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from audio.model import Jasmine2Pipeline

def main():
    print("=== Jasmine 2.0 Long Audio Chunking Test ===\n")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        try:
            with open("config.json", "r") as f:
                config = json.load(f)
                gemini_api_key = config.get("gemini_api_key")
        except FileNotFoundError:
            pass

    pipeline = Jasmine2Pipeline(
        csm_model="sesame/csm-1b",
        llm_model="Qwen/Qwen2.5-1.5B-Instruct",
        device=device,
        gemini_api_key=gemini_api_key
    )

    reference_audio = "persona/jasmine.wav" if os.path.exists("persona/jasmine.wav") else None
    reference_text = None
    if reference_audio and os.path.exists("persona/jasmine.txt"):
        with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
            reference_text = f.read().strip()
            
    # A very long, multi-sentence paragraph with double dashes to test sanitization and chunking
    long_text = "Hello! I am Jasmine, your personal AI assistant. Today, I'm testing my new audio chunking architecture--which is super exciting! Previously, if you gave me a really long paragraph, my text-to-speech engine would just cut off after ten seconds or start making weird hallucinated noises. But now? Now I can talk forever! I can read you an entire audiobook if you want me to. I process each sentence one by one, and then computationally stitch them together into a single, seamless audio file. Isn't that incredible? Let me know if you can hear any seams between these sentences."
    
    print(f"\n[Test Prompt]: {long_text}")
    print("\nGenerating audio (this may take a while since it's generating multiple chunks)...")
    
    start_time = time.time()
    
    audio = pipeline.csm.generate(
        text=long_text,
        speaker=0,
        emotion=None,
        reference_audio_path=reference_audio,
        reference_text=reference_text
    )
    
    end_time = time.time()
    print(f"\n[Generation Time]: {end_time - start_time:.2f} seconds")
    
    output_filename = "tests/test_long_audio.wav"
    pipeline.csm.save_audio(audio, output_filename)
    print(f"  [SUCCESS] Audio saved to: {output_filename}")

if __name__ == "__main__":
    main()

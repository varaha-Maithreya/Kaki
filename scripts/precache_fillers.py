import os
import sys
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio.model import Jasmine2Pipeline

def main():
    print("Pre-caching conversational fillers...")
    
    # Ensure directory exists
    os.makedirs("persona/fillers", exist_ok=True)
    
    pipeline = Jasmine2Pipeline(
        csm_model="sesame/csm-1b",
        llm_model="Qwen/Qwen2.5-1.5B-Instruct",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    reference_audio = "persona/jasmine.wav" if os.path.exists("persona/jasmine.wav") else None
    reference_text = None
    if reference_audio and os.path.exists("persona/jasmine.txt"):
        with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
            reference_text = f.read().strip()
            
    fillers = [
        "Hmm...",
        "Let me see...",
        "Give me a second...",
        "Um...",
        "Ah, let me check that...",
        "Hold on a moment..."
    ]
    
    for i, filler in enumerate(fillers):
        print(f"Generating filler {i+1}/{len(fillers)}: '{filler}'")
        audio = pipeline.csm.generate(
            text=filler,
            speaker=0,
            emotion=None,
            reference_audio_path=reference_audio,
            reference_text=reference_text
        )
        if audio is not None:
            output_path = f"persona/fillers/filler_{i}.wav"
            pipeline.csm.save_audio(audio, output_path)
            print(f"Saved {output_path}")

    print("Pre-caching complete.")

if __name__ == "__main__":
    main()

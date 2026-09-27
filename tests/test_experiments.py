import torch
import os
import sys
import json

# Force UTF-8 encoding for Windows console to handle Telugu characters
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Jasmine2Pipeline

def main():
    print("=== Jasmine 2.0 Experimental Tests (Sadness & Telugu) ===\n")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Use Gemini API key if available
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
            
    tests = [
        {
            "filename": "tests/test_sad.wav",
            "prompt": "I have some terrible news. Act absolutely devastated and heartbroken. Tell me that our biggest client just cancelled the contract."
        },
        {
            "filename": "tests/test_telugu.wav",
            "prompt": "Introduce yourself in Telugu. Keep it to one short sentence."
        }
    ]

    for test in tests:
        print(f"\n[Test Prompt]: {test['prompt']}")
        
        result = pipeline.chat(
            user_text=test['prompt'],
            history=[],
            reference_audio_path=reference_audio,
            reference_text=reference_text
        )
        
        print(f"  [LLM Response]: {result['text']}")
        print(f"  [Emotion]: {result.get('emotion', 'unknown')}")
        
        audio = result['audio']
        pipeline.csm.save_audio(audio, test['filename'])
        print(f"  [SUCCESS] Audio saved to: {test['filename']}")

if __name__ == "__main__":
    main()

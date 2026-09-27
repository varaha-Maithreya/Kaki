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
    print("=== Jasmine 2.0 Async Chat Streaming Test ===\n")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        try:
            with open("config.json", "r") as f:
                config = json.load(f)
                gemini_api_key = config.get("gemini_api_key")
        except FileNotFoundError:
            print("WARNING: No GEMINI_API_KEY found in env or config.json. Async chat might fail if it routes to Gemini.")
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
            
    # Force a long generation from the LLM
    prompt = "Can you tell me a detailed story about a brave knight fighting a dragon? Make it at least three paragraphs long."
    
    print(f"\n[User Prompt]: {prompt}")
    print("\nStarting async chat generation. You should hear a filler audio first, followed by the generated sentences.\n")
    
    start_time = time.time()
    
    # chat_async will handle the playback automatically via the background queue player
    result = pipeline.chat_async(
        user_text=prompt,
        history=[],
        reference_audio_path=reference_audio,
        reference_text=reference_text
    )
    
    end_time = time.time()
    
    print(f"\n[Generation Time (End of Stream)]: {end_time - start_time:.2f} seconds")
    print(f"\n[Final Text]:\n{result['text']}")
    
    # Wait for the player to finish any remaining queued audio
    print("\nWaiting for audio playback to finish...")
    if hasattr(pipeline.csm, 'player'):
        pipeline.csm.player.wait()
        
    print("\n[SUCCESS] Async chat test completed.")

if __name__ == "__main__":
    main()

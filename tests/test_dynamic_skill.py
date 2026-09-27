import os
import sys
import json
import torch

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Jasmine2Pipeline

def main():
    print("=== Jasmine 2.0 Dynamic Skill / Self-Coding Test ===\n")
    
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
            
    test_prompt = "Can you write a script to check my computer's current CPU usage and tell me what it is?"
    
    print(f"\n[Test Prompt]: {test_prompt}")
    
    # 1. First test the router
    intent = pipeline.router.route(test_prompt)
    print(f"  [Router Categorized As]: {intent['mode']} (Handler: {intent['handler']})")
    
    # 2. Run the full chat pipeline
    result = pipeline.chat(
        test_prompt, 
        history=[],
        reference_audio_path=reference_audio,
        reference_text=reference_text
    )
    
    print(f"\n  [Jasmine Final Text]: {result['text']}")
    
    output_filename = "tests/test_dynamic_cpu.wav"
    pipeline.csm.save_audio(result['audio'], output_filename)
    print(f"  [SUCCESS] Audio saved to: {output_filename}")

if __name__ == "__main__":
    main()

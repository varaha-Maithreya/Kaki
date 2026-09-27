import torch
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoProcessor
from model import Jasmine2Pipeline

# ============================================
# Jasmine Pipeline Test Script
# ============================================

print("=== Jasmine 2.0 Pipeline Test ===\n")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# Initialize pipeline
print("\n[1/3] Loading Pipeline...")
# Use Gemini API key if available
import json
try:
    with open("config.json", "r") as f:
        config = json.load(f)
        gemini_api_key = config.get("gemini_api_key")
except FileNotFoundError:
    gemini_api_key = os.environ.get("GEMINI_API_KEY")

pipeline = Jasmine2Pipeline(
    csm_model="sesame/csm-1b",
    llm_model="Qwen/Qwen2.5-1.5B-Instruct",
    device=device,
    gemini_api_key=gemini_api_key
)

print("\n[2/3] Generating Persona Audio...")
reference_audio = "persona/jasmine.wav" if os.path.exists("persona/jasmine.wav") else None
reference_text = None
if reference_audio and os.path.exists("persona/jasmine.txt"):
    with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
        reference_text = f.read().strip()
    print(f"  Using Reference Persona: {reference_audio}")
else:
    print("  No persona.wav found, skipping voice cloning context.")

print("\n[3/3] Running end-to-end inference...")
test_text = "I would love to dive into your sales pipeline and hunt down those sweet, sweet new deals for you!"
print(f"  User input: '{test_text}'")

try:
    result = pipeline.chat(
        test_text, 
        history=[],
        reference_audio_path=reference_audio,
        reference_text=reference_text
    )
    print(f"\n  [LLM Response]: {result['text']}")
    print(f"  [Emotion]: {result['emotion']}")
    print(f"  [Route]: {result['route']}")
    
    output_path = "test_output.wav"
    pipeline.csm.save_audio(result['audio'], output_path)
    print(f"\n  [SUCCESS] Pipeline generated audio and saved to: {output_path}")
    
except Exception as e:
    print(f"  [ERROR] Pipeline failed: {e}")
    import traceback
    traceback.print_exc()

print("\n=== Done ===")

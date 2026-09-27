"""
Benchmark script for Strategy 1: Eigenspace Voice Burning
"""
import os
import sys
import time
import torch
import soundfile as sf
import numpy as np

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio.model import CSMAudioGenerator

def main():
    print("=" * 60, flush=True)
    print("CSM-1B EIGENSPACE VOICE BURNING BENCHMARK", flush=True)
    print("=" * 60, flush=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = CSMAudioGenerator(model_path="sesame/csm-1b", device=device)
    
    ref_audio = "persona/jasmine.wav"
    with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
        ref_text = f.read().strip()
        
    test_sentence = "Oh, goody, another tale of a shiny man in metal pants going up against a giant, misunderstood reptile."
    
    # 1. Baseline: Generate with reference audio in context
    print("\n--- BASELINE: Standard KV Cache Context ---", flush=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    baseline_audio = generator.generate(
        text=test_sentence,
        reference_audio_path=ref_audio,
        reference_text=ref_text
    )
    
    torch.cuda.synchronize()
    baseline_time = time.perf_counter() - start
    
    baseline_audio_np = baseline_audio[0] if isinstance(baseline_audio, list) else baseline_audio
    if torch.is_tensor(baseline_audio_np):
        baseline_audio_np = baseline_audio_np.cpu().numpy().astype(np.float32)
    if baseline_audio_np.ndim > 1:
        baseline_audio_np = baseline_audio_np.squeeze()
        
    baseline_dur = len(baseline_audio_np) / 24000
    baseline_rtf = baseline_time / baseline_dur if baseline_dur > 0 else float('inf')
    
    print(f"  Time: {baseline_time:.2f}s | Audio: {baseline_dur:.2f}s | RTF: {baseline_rtf:.2f}x", flush=True)
    sf.write("tests/voice_baseline.wav", baseline_audio_np, 24000)
    
    # 2. Voice Burning: Inject eigenspace into MLPs
    print("\n--- BURNING VOICE TIMBRE ---", flush=True)
    burn_start = time.perf_counter()
    generator.burn_persona(ref_audio, ref_text)
    burn_time = time.perf_counter() - burn_start
    print(f"  Voice burning took: {burn_time:.2f}s", flush=True)
    
    # 3. Strategy 1: Generate WITHOUT reference audio in context
    print("\n--- STRATEGY 1: Eigenspace Voice Burning ---", flush=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    # Since persona is burned, model.generate will skip attaching the reference audio tokens
    burned_audio = generator.generate(
        text=test_sentence,
        reference_audio_path=ref_audio,
        reference_text=ref_text
    )
    
    torch.cuda.synchronize()
    burned_time = time.perf_counter() - start
    
    burned_audio_np = burned_audio[0] if isinstance(burned_audio, list) else burned_audio
    if torch.is_tensor(burned_audio_np):
        burned_audio_np = burned_audio_np.cpu().numpy().astype(np.float32)
    if burned_audio_np.ndim > 1:
        burned_audio_np = burned_audio_np.squeeze()
        
    burned_dur = len(burned_audio_np) / 24000
    burned_rtf = burned_time / burned_dur if burned_dur > 0 else float('inf')
    
    print(f"  Time: {burned_time:.2f}s | Audio: {burned_dur:.2f}s | RTF: {burned_rtf:.2f}x", flush=True)
    sf.write("tests/voice_burned.wav", burned_audio_np, 24000)
    
    # Summary
    print("\n" + "=" * 60, flush=True)
    print("RESULTS SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(f"{'Method':<20} {'Time':>8} {'Audio':>8} {'RTF':>8} {'Speedup':>8}", flush=True)
    print("-" * 60, flush=True)
    print(f"{'Baseline':<20} {baseline_time:>7.2f}s {baseline_dur:>7.2f}s {baseline_rtf:>7.2f}x {'1.00x':>8}", flush=True)
    print(f"{'Burned':<20} {burned_time:>7.2f}s {burned_dur:>7.2f}s {burned_rtf:>7.2f}x {baseline_time/burned_time:>7.2f}x", flush=True)
    
if __name__ == "__main__":
    main()

import time
import torch
import warnings
warnings.filterwarnings("ignore")

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audio.model import CSMAudioGenerator

def benchmark():
    print("="*60)
    print("CSM-1B JACOBI RVQ DECOUPLING BENCHMARK")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    csm = CSMAudioGenerator("sesame/csm-1b", device=device)
    
    # Text to generate (single sentence to avoid generation chunking hallucination timeouts)
    test_text = "This should be much faster."
    
    print("\n--- BASELINE: Sequential Depth Decoder ---")
    start = time.time()
    audio_baseline = csm.generate(
        text=test_text,
        reference_audio_path="persona/jasmine.wav",
        reference_text="Well... I guess I'm Jasmine now."
    )
    end = time.time()
    
    # Calculate RTF
    audio_dur = audio_baseline.shape[-1] / 24000
    gen_time_baseline = end - start
    rtf_baseline = gen_time_baseline / audio_dur
    
    print(f"  Time: {gen_time_baseline:.2f}s | Audio: {audio_dur:.2f}s | RTF: {rtf_baseline:.2f}x")
    csm.save_audio(audio_baseline, "benchmark_baseline_jacobi.wav")
    
    print("\n--- STRATEGY 2: Jacobi RVQ Decoupling ---")
    
    # 1. Calibrate
    csm.calibrate_jacobi(
        reference_audio_path="persona/jasmine.wav", 
        reference_text="Well... I guess I'm Jasmine now.",
        num_frames=800
    )
    
    # 2. Apply decoupling hook
    csm.apply_jacobi()
    
    print("\n[Jacobi RVQ] Generating decoupled audio...")
    start = time.time()
    audio_decoupled = csm.generate(
        text=test_text,
        reference_audio_path="persona/jasmine.wav",
        reference_text="Well... I guess I'm Jasmine now."
    )
    end = time.time()
    
    audio_dur_decoupled = audio_decoupled.shape[-1] / 24000
    gen_time_decoupled = end - start
    rtf_decoupled = gen_time_decoupled / audio_dur_decoupled
    
    print(f"  Time: {gen_time_decoupled:.2f}s | Audio: {audio_dur_decoupled:.2f}s | RTF: {rtf_decoupled:.2f}x")
    csm.save_audio(audio_decoupled, "benchmark_decoupled.wav")
    
    speedup = rtf_baseline / rtf_decoupled
    
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"{'Method':<25} {'Time':>7} {'Audio':>7} {'RTF':>9} {'Speedup':>7}")
    print("-" * 60)
    print(f"{'Baseline':<25} {gen_time_baseline:>6.2f}s {audio_dur:>6.2f}s {rtf_baseline:>8.2f}x {'1.00x':>7}")
    print(f"{'Jacobi Decoupled':<25} {gen_time_decoupled:>6.2f}s {audio_dur_decoupled:>6.2f}s {rtf_decoupled:>8.2f}x {speedup:>7.2f}x")

if __name__ == "__main__":
    benchmark()

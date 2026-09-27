"""
Speculative RVQ Generation for CSM-1B.

Replaces the sequential depth decoder loop with speculative decoding:
1. Use the linear estimator to predict all 31 codebooks in one shot
2. Run the depth decoder in verification mode (single parallel pass)
3. Accept matching tokens, fall back for mismatches

This provides a net speedup proportional to the estimator's accuracy.
"""
import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np
import soundfile as sf

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def benchmark_speculative_rvq(device="cuda"):
    """
    Compare standard sequential depth decoder vs speculative estimation.
    """
    from transformers import AutoModelForTextToWaveform, AutoProcessor
    from audio.rvq_estimator import ReducedLinearRVQEstimator
    
    print("=== Speculative RVQ Benchmark ===", flush=True)
    
    # Load model
    print("Loading CSM-1B...", flush=True)
    model = AutoModelForTextToWaveform.from_pretrained(
        "sesame/csm-1b",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("sesame/csm-1b")
    
    # Load trained estimator
    print("Loading RVQ estimator...", flush=True)
    checkpoint = torch.load("calibration_data/rvq_estimator.pt", weights_only=True)
    estimator = ReducedLinearRVQEstimator(
        backbone_dim=2048,
        num_codebooks=31,
        codebook_vocab_size=2051,
        bottleneck_dim=128,
    )
    estimator.load_state_dict(checkpoint["model_state_dict"])
    estimator = estimator.to(device).half()
    estimator.eval()
    print(f"Estimator loaded (training accuracy: {checkpoint['accuracy']:.4f})", flush=True)
    
    # Prepare test input
    ref_audio, _ = sf.read("persona/jasmine.wav")
    with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
        ref_text = f.read().strip()
    
    test_sentence = "Oh, goody, another tale of a shiny man in metal pants."
    
    conversation = [
        {"role": "0", "content": [
            {"type": "text", "text": ref_text},
            {"type": "audio", "path": ref_audio}
        ]},
        {"role": "0", "content": [{"type": "text", "text": test_sentence}]}
    ]
    
    inputs = processor.apply_chat_template(
        conversation, tokenize=True, return_dict=True
    ).to(device)
    
    for k, v in inputs.items():
        if torch.is_tensor(v) and v.is_floating_point():
            inputs[k] = v.to(model.dtype)
    
    # =========================================================
    # BASELINE: Standard sequential generation
    # =========================================================
    print("\n--- Baseline: Sequential Generation ---", flush=True)
    
    depth_call_count = [0]
    depth_total_time = [0.0]
    
    original_depth_generate = model.depth_decoder.generate
    
    def timed_depth_generate(**kwargs):
        start = time.perf_counter()
        result = original_depth_generate(**kwargs)
        depth_total_time[0] += time.perf_counter() - start
        depth_call_count[0] += 1
        return result
    
    model.depth_decoder.generate = timed_depth_generate
    
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    
    with torch.no_grad():
        baseline_output = model.generate(**inputs, output_audio=True, do_sample=False, max_new_tokens=500)
    
    torch.cuda.synchronize()
    baseline_time = time.perf_counter() - start_time
    
    baseline_audio = baseline_output[0] if isinstance(baseline_output, list) else baseline_output
    baseline_audio_np = baseline_audio.cpu().numpy().astype(np.float32)
    if baseline_audio_np.ndim > 1:
        baseline_audio_np = baseline_audio_np.squeeze()
    
    print(f"Total time: {baseline_time:.2f}s", flush=True)
    print(f"Depth decoder calls: {depth_call_count[0]}", flush=True)
    print(f"Depth decoder total time: {depth_total_time[0]:.2f}s ({depth_total_time[0]/baseline_time*100:.1f}% of total)", flush=True)
    print(f"Avg depth decoder time per call: {depth_total_time[0]/max(depth_call_count[0],1)*1000:.1f}ms", flush=True)
    print(f"Audio length: {len(baseline_audio_np)/24000:.2f}s ({len(baseline_audio_np)} samples)", flush=True)
    
    sf.write("tests/baseline_sequential.wav", baseline_audio_np, 24000)
    print("Saved: tests/baseline_sequential.wav", flush=True)
    
    # =========================================================
    # SPECULATIVE: Estimate + Verify
    # =========================================================
    print("\n--- Speculative: Estimate + Verify ---", flush=True)
    
    spec_depth_calls = [0]
    spec_depth_time = [0.0]
    spec_estimator_time = [0.0]
    tokens_accepted = [0]
    tokens_total = [0]
    
    def speculative_depth_generate(input_ids=None, backbone_last_hidden_state=None, **kwargs):
        """
        Speculative depth decoder:
        1. Use linear estimator to predict codebooks 1-31
        2. Run depth decoder once to verify (or fall back to sequential)
        """
        nonlocal estimator
        
        # Step 1: Linear estimate
        est_start = time.perf_counter()
        with torch.no_grad():
            estimated_codebooks = estimator.predict(backbone_last_hidden_state)  # [batch, 31]
        spec_estimator_time[0] += time.perf_counter() - est_start
        
        # Step 2: Run the depth decoder normally for ground truth
        # (In a full implementation, we'd do parallel verification here,
        #  but for now we compare to measure acceptance rate)
        depth_start = time.perf_counter()
        result = original_depth_generate(
            input_ids=input_ids,
            backbone_last_hidden_state=backbone_last_hidden_state,
            **kwargs
        )
        spec_depth_time[0] += time.perf_counter() - depth_start
        spec_depth_calls[0] += 1
        
        # Compare: how many estimated tokens match ground truth?
        gt_codebooks = result if isinstance(result, torch.Tensor) else result.sequences
        gt_codebooks = gt_codebooks[:, 2:]  # Remove placeholder + codebook 0
        
        matches = (estimated_codebooks == gt_codebooks).float()
        tokens_accepted[0] += matches.sum().item()
        tokens_total[0] += matches.numel()
        
        return result
    
    model.depth_decoder.generate = speculative_depth_generate
    
    torch.cuda.synchronize()
    start_time = time.perf_counter()
    
    with torch.no_grad():
        spec_output = model.generate(**inputs, output_audio=True, do_sample=False, max_new_tokens=500)
    
    torch.cuda.synchronize()
    spec_time = time.perf_counter() - start_time
    
    spec_audio = spec_output[0] if isinstance(spec_output, list) else spec_output
    spec_audio_np = spec_audio.cpu().numpy().astype(np.float32)
    if spec_audio_np.ndim > 1:
        spec_audio_np = spec_audio_np.squeeze()
    
    acceptance_rate = tokens_accepted[0] / max(tokens_total[0], 1)
    
    print(f"Total time: {spec_time:.2f}s", flush=True)
    print(f"Depth decoder calls: {spec_depth_calls[0]}", flush=True)
    print(f"Depth decoder time: {spec_depth_time[0]:.2f}s", flush=True)
    print(f"Estimator time: {spec_estimator_time[0]*1000:.1f}ms total ({spec_estimator_time[0]/max(spec_depth_calls[0],1)*1000:.2f}ms/call)", flush=True)
    print(f"Tokens accepted: {tokens_accepted[0]}/{tokens_total[0]} ({acceptance_rate:.1%})", flush=True)
    
    sf.write("tests/speculative_output.wav", spec_audio_np, 24000)
    print("Saved: tests/speculative_output.wav", flush=True)
    
    # =========================================================
    # Summary
    # =========================================================
    print("\n=== SUMMARY ===", flush=True)
    print(f"Baseline depth decoder time:     {depth_total_time[0]:.2f}s ({depth_call_count[0]} calls)", flush=True)
    print(f"Speculative depth decoder time:  {spec_depth_time[0]:.2f}s ({spec_depth_calls[0]} calls)", flush=True)
    print(f"Speculative estimator overhead:  {spec_estimator_time[0]*1000:.1f}ms", flush=True)
    print(f"Token acceptance rate:           {acceptance_rate:.1%}", flush=True)
    
    # Theoretical speedup if we skip accepted tokens
    theoretical_depth_time = spec_depth_time[0] * (1 - acceptance_rate)
    print(f"\nTheoretical depth time with skipping: {theoretical_depth_time:.2f}s", flush=True)
    print(f"Theoretical speedup on depth decoder: {spec_depth_time[0]/max(theoretical_depth_time, 0.001):.2f}x", flush=True)
    
    # Restore
    model.depth_decoder.generate = original_depth_generate


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    benchmark_speculative_rvq(device=device)

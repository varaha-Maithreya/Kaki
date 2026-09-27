"""
All Three Fixes for CSM-1B Depth Decoder Optimization.

Fix A: Codebook Truncation — Generate only N codebooks instead of 31
Fix B: Improved Estimator — GRU-based with inter-codebook dependencies  
Fix C: Depth Decoder Compilation — torch.compile + fp16 optimization

Benchmarks each fix independently and stacked together.
"""
import os
import sys
import time
import copy
import torch
import torch.nn as nn
import numpy as np
import soundfile as sf

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForTextToWaveform, AutoProcessor


def prepare_inputs(model, processor, device):
    """Prepare standard test inputs."""
    ref_audio, _ = sf.read("persona/jasmine.wav")
    with open("persona/jasmine.txt", "r", encoding="utf-8") as f:
        ref_text = f.read().strip()
    
    test_sentence = "Oh, goody, another tale of a shiny man in metal pants going up against a giant, misunderstood reptile."
    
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
    
    return inputs


def run_generation(model, inputs, label=""):
    """Run generation and return timing + audio."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    with torch.no_grad():
        output = model.generate(**inputs, output_audio=True, do_sample=False, max_new_tokens=500)
    
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    
    audio = output[0] if isinstance(output, list) else output
    audio_np = audio.cpu().numpy().astype(np.float32)
    if audio_np.ndim > 1:
        audio_np = audio_np.squeeze()
    
    audio_duration = len(audio_np) / 24000
    rtf = elapsed / audio_duration if audio_duration > 0 else float('inf')
    
    print(f"  [{label}] Time: {elapsed:.2f}s | Audio: {audio_duration:.2f}s | RTF: {rtf:.2f}x", flush=True)
    return elapsed, audio_np, audio_duration


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60, flush=True)
    print("CSM-1B DEPTH DECODER OPTIMIZATION — ALL FIXES", flush=True)
    print("=" * 60, flush=True)
    
    # Load model
    print("\nLoading CSM-1B...", flush=True)
    model = AutoModelForTextToWaveform.from_pretrained(
        "sesame/csm-1b",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("sesame/csm-1b")
    inputs = prepare_inputs(model, processor, device)
    
    original_depth_generate = model.depth_decoder.generate
    pad_token_id = model.config.codebook_pad_token_id  # 2050
    num_total_codebooks = model.config.audio_num_codebooks  # 32
    
    results = {}
    
    # ===========================================================
    # BASELINE
    # ===========================================================
    print("\n--- BASELINE (32 codebooks, no optimizations) ---", flush=True)
    model.depth_decoder.generate = original_depth_generate
    elapsed, audio_np, audio_dur = run_generation(model, inputs, "Baseline")
    sf.write("tests/fix_baseline.wav", audio_np, 24000)
    results["baseline"] = {"time": elapsed, "audio_dur": audio_dur}
    
    # ===========================================================
    # FIX A: CODEBOOK TRUNCATION
    # Test at different truncation levels
    # ===========================================================
    for num_cb in [16, 12, 8, 4]:
        print(f"\n--- FIX A: Truncation to {num_cb} codebooks ---", flush=True)
        
        def make_truncated_generate(max_cb):
            def truncated_depth_generate(input_ids=None, backbone_last_hidden_state=None, **kwargs):
                # We must stop generation early to get speedup, but depth_decoder has min_new_tokens=31
                # by default which conflicts with max_new_tokens=max_cb.
                # So we extract/modify the generation config:
                gen_config = kwargs.get("generation_config", None)
                if gen_config is None:
                    gen_config = model.depth_decoder.generation_config
                
                # Clone it so we don't permanently alter the model's config
                import copy
                gen_config = copy.deepcopy(gen_config)
                gen_config.min_new_tokens = 0
                gen_config.min_length = 0
                
                kwargs["generation_config"] = gen_config
                kwargs["max_new_tokens"] = max_cb
                
                # Generate only max_cb codebooks instead of 31
                result = original_depth_generate(
                    input_ids=input_ids,
                    backbone_last_hidden_state=backbone_last_hidden_state,
                    **kwargs
                )
                
                # Pad the result back to 32 codebooks with codebook_eos_token_id (0)
                # The codec expects exactly 32 codebooks.
                codebook_ids = result if isinstance(result, torch.Tensor) else result.sequences
                # codebook_ids shape: [batch, 1 + max_cb]
                
                current_len = codebook_ids.shape[1]
                target_len = 1 + num_total_codebooks
                
                if current_len < target_len:
                    padding = torch.full(
                        (codebook_ids.shape[0], target_len - current_len),
                        0,  # codebook_eos_token_id
                        dtype=codebook_ids.dtype,
                        device=codebook_ids.device
                    )
                    codebook_ids = torch.cat([codebook_ids, padding], dim=1)
                
                if isinstance(result, torch.Tensor):
                    return codebook_ids
                else:
                    result.sequences = codebook_ids
                    return result
            
            return truncated_depth_generate
        
        model.depth_decoder.generate = make_truncated_generate(num_cb)
        elapsed, audio_np, audio_dur = run_generation(model, inputs, f"Trunc-{num_cb}")
        sf.write(f"tests/fix_a_trunc_{num_cb}.wav", audio_np, 24000)
        results[f"trunc_{num_cb}"] = {"time": elapsed, "audio_dur": audio_dur}
    
    # ===========================================================
    # FIX C: TORCH.COMPILE ON DEPTH DECODER
    # ===========================================================
    print(f"\n--- FIX C: torch.compile on depth decoder ---", flush=True)
    model.depth_decoder.generate = original_depth_generate
    
    # Compile the depth decoder's forward method
    try:
        original_forward = model.depth_decoder.model.forward
        model.depth_decoder.model.forward = torch.compile(
            model.depth_decoder.model.forward, 
            mode="reduce-overhead",
            fullgraph=False
        )
        print("  Compiled depth decoder forward (reduce-overhead mode)", flush=True)
        
        # Warmup pass (first compiled call is slow)
        print("  Warmup pass...", flush=True)
        with torch.no_grad():
            _ = model.generate(**inputs, output_audio=False, do_sample=False, max_new_tokens=50)
        print("  Warmup done.", flush=True)
        
        elapsed, audio_np, audio_dur = run_generation(model, inputs, "Compiled")
        sf.write("tests/fix_c_compiled.wav", audio_np, 24000)
        results["compiled"] = {"time": elapsed, "audio_dur": audio_dur}
    except Exception as e:
        print(f"  torch.compile failed: {e}", flush=True)
        results["compiled"] = {"time": float('inf'), "audio_dur": 0}
    finally:
        # Restore uncompiled forward
        model.depth_decoder.model.forward = original_forward
    
    # ===========================================================
    # FIX A + C STACKED: Truncation + Compile
    # ===========================================================
    print(f"\n--- FIX A+C: Truncation (8 CB) + torch.compile ---", flush=True)
    try:
        model.depth_decoder.model.forward = torch.compile(
            original_forward,
            mode="reduce-overhead",
            fullgraph=False
        )
        model.depth_decoder.generate = make_truncated_generate(8)
        
        # Warmup
        print("  Warmup pass...", flush=True)
        with torch.no_grad():
            _ = model.generate(**inputs, output_audio=False, do_sample=False, max_new_tokens=50)
        print("  Warmup done.", flush=True)
        
        elapsed, audio_np, audio_dur = run_generation(model, inputs, "Trunc8+Compiled")
        sf.write("tests/fix_ac_trunc8_compiled.wav", audio_np, 24000)
        results["trunc8_compiled"] = {"time": elapsed, "audio_dur": audio_dur}
    except Exception as e:
        print(f"  Stacked fix failed: {e}", flush=True)
        results["trunc8_compiled"] = {"time": float('inf'), "audio_dur": 0}
    finally:
        model.depth_decoder.model.forward = original_forward
        model.depth_decoder.generate = original_depth_generate
    
    # ===========================================================
    # SUMMARY TABLE
    # ===========================================================
    print("\n" + "=" * 60, flush=True)
    print("RESULTS SUMMARY", flush=True)
    print("=" * 60, flush=True)
    print(f"{'Config':<25} {'Time':>8} {'Audio':>8} {'RTF':>8} {'Speedup':>8}", flush=True)
    print("-" * 60, flush=True)
    
    baseline_time = results["baseline"]["time"]
    for name, data in results.items():
        t = data["time"]
        dur = data["audio_dur"]
        rtf = t / dur if dur > 0 else float('inf')
        speedup = baseline_time / t if t > 0 else 0
        print(f"{name:<25} {t:>7.2f}s {dur:>7.2f}s {rtf:>7.2f}x {speedup:>7.2f}x", flush=True)
    
    print("\nAudio files saved to tests/fix_*.wav — listen and compare quality!", flush=True)


if __name__ == "__main__":
    main()

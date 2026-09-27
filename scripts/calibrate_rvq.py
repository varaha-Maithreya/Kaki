"""
Calibration script for Jacobi RVQ Decoupling (Strategy 2).

Uses PyTorch forward hooks on the depth decoder to intercept
(backbone_last_hidden_state, generated_codebook_tokens) pairs
without needing to monkey-patch the generation loop.
"""
import os
import sys
import torch
import numpy as np
import soundfile as sf

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import AutoModelForTextToWaveform, AutoProcessor


def collect_calibration_data(num_frames=50, device="cuda"):
    """
    Run CSM generation and use forward hooks to intercept
    backbone hidden states and depth decoder outputs at each timestep.
    """
    print("Loading CSM-1B for calibration...", flush=True)
    model = AutoModelForTextToWaveform.from_pretrained(
        "sesame/csm-1b",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("sesame/csm-1b")
    
    # Storage for intercepted data
    captured_backbone_hiddens = []
    captured_codebook_outputs = []
    
    # Hook on the depth decoder's generate to capture inputs
    original_depth_generate = model.depth_decoder.generate
    
    def hooked_depth_generate(input_ids=None, backbone_last_hidden_state=None, **kwargs):
        """Intercept depth decoder generate calls to record I/O."""
        # Record the backbone hidden state (input to depth decoder)
        if backbone_last_hidden_state is not None:
            captured_backbone_hiddens.append(
                backbone_last_hidden_state.detach().cpu().float()
            )
        
        # Run original depth decoder
        result = original_depth_generate(
            input_ids=input_ids,
            backbone_last_hidden_state=backbone_last_hidden_state,
            **kwargs
        )
        
        # Record the output codebooks
        codebook_ids = result if isinstance(result, torch.Tensor) else result.sequences
        # codebook_ids shape: [batch, 32+1] (includes placeholder at pos 0)
        # Remove placeholder, keep codebooks 0-31
        captured_codebook_outputs.append(
            codebook_ids[:, 1:].detach().cpu()
        )
        
        if len(captured_backbone_hiddens) % 10 == 0:
            print(f"  Captured {len(captured_backbone_hiddens)} frames...", flush=True)
        
        return result
    
    # Also need to capture codebook 0 (from backbone)
    # It's passed as input_ids[0, 1] to depth decoder (first_codebook_ids)
    captured_codebook0 = []
    
    def hooked_depth_generate_with_cb0(input_ids=None, backbone_last_hidden_state=None, **kwargs):
        """Intercept depth decoder to record backbone hidden + all codebooks including cb0."""
        if backbone_last_hidden_state is not None:
            captured_backbone_hiddens.append(
                backbone_last_hidden_state.detach().cpu().float()
            )
        
        # input_ids contains [placeholder, codebook_0_token]
        if input_ids is not None:
            cb0 = input_ids[:, 1:2]  # [batch, 1] — codebook 0 from backbone
            captured_codebook0.append(cb0.detach().cpu())
        
        result = original_depth_generate(
            input_ids=input_ids,
            backbone_last_hidden_state=backbone_last_hidden_state,
            **kwargs
        )
        
        codebook_ids = result if isinstance(result, torch.Tensor) else result.sequences
        # codebook_ids[:, 1:] gives codebooks 0-31 (placeholder removed)
        captured_codebook_outputs.append(
            codebook_ids[:, 1:].detach().cpu()  # [batch, 32]
        )
        
        if len(captured_backbone_hiddens) % 10 == 0:
            print(f"  Captured {len(captured_backbone_hiddens)} frames...", flush=True)
        
        return result
    
    # Apply the hook
    model.depth_decoder.generate = hooked_depth_generate_with_cb0
    
    # Prepare calibration data
    reference_audio_path = "persona/jasmine.wav"
    reference_text_path = "persona/jasmine.txt"
    
    ref_audio, _ = sf.read(reference_audio_path)
    with open(reference_text_path, "r", encoding="utf-8") as f:
        ref_text = f.read().strip()
    
    calibration_sentences = [
        "Oh, goody, another tale of a shiny man in metal pants going up against a giant, misunderstood reptile.",
        "Fine, let's do this! Our hero is Sir Alistair, and honestly? The guy was dripping sweat.",
        "He's standing at the mouth of the Brimstone Crag, which smells exactly like sulfur and poor life choices.",
        "Then, the main event arrives. Out of the pitch-black cavern slithers Vermithrax.",
        "The actual fight is a total, chaotic mess. Vermithrax unleashes a torrent of white-hot flame.",
        "Um, let me think about that for a second. That's actually a really interesting question.",
        "Ah! There is nothing quite like the smell of charred hope in the morning.",
    ]
    
    for i, sentence in enumerate(calibration_sentences):
            
        print(f"\n[Calibration {i+1}/{len(calibration_sentences)}] '{sentence[:60]}...'", flush=True)
        
        conversation = [
            {"role": "0", "content": [
                {"type": "text", "text": ref_text},
                {"type": "audio", "path": ref_audio}
            ]},
            {"role": "0", "content": [{"type": "text", "text": sentence}]}
        ]
        
        inputs = processor.apply_chat_template(
            conversation, tokenize=True, return_dict=True
        ).to(device)
        
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.is_floating_point():
                inputs[k] = v.to(model.dtype)
        
        with torch.no_grad():
            model.generate(**inputs, output_audio=False, do_sample=False, max_new_tokens=500)
        
        print(f"  Total frames: {len(captured_backbone_hiddens)}", flush=True)
    
    # Restore original
    model.depth_decoder.generate = original_depth_generate
    
    print(f"\nCollected {len(captured_backbone_hiddens)} total frames across {len(calibration_sentences)} sentences.", flush=True)
    
    if not captured_backbone_hiddens:
        print("ERROR: No calibration data collected!", flush=True)
        return None, None
    
    backbone_hiddens = torch.cat(captured_backbone_hiddens, dim=0)  # [N, 2048]
    codebook_outputs = torch.cat(captured_codebook_outputs, dim=0)  # [N, 32]
    
    print(f"\n=== Calibration Complete ===", flush=True)
    print(f"Backbone hiddens shape: {backbone_hiddens.shape}", flush=True)
    print(f"Codebook outputs shape: {codebook_outputs.shape}", flush=True)
    
    # Save
    os.makedirs("calibration_data", exist_ok=True)
    torch.save(backbone_hiddens, "calibration_data/backbone_hiddens.pt")
    torch.save(codebook_outputs, "calibration_data/codebook_outputs.pt")
    print("Saved to calibration_data/", flush=True)
    
    return backbone_hiddens, codebook_outputs


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== RVQ Calibration Script (Hook-based) ===", flush=True)
    print(f"Device: {device}", flush=True)
    
    backbone_hiddens, codebook_outputs = collect_calibration_data(
        num_frames=5000,
        device=device
    )
    
    if backbone_hiddens is not None:
        print(f"\nCalibration data ready. Next: python audio/rvq_estimator.py", flush=True)

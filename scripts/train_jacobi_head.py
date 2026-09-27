import torch
import torch.nn.functional as F
import torch.optim as optim
import time
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForTextToWaveform
import re

import sys
sys.path.append(".")
from audio.jacobi_mlp import JacobiRVQHead

def generate_distillation_data(csm, test_text, reference_audio_path="persona/jasmine.wav", reference_text="Well... I guess I'm Jasmine now."):
    """
    Generates synthetic distillation data by hooking into the depth decoder.
    Returns collected (hidden_states, target_codebooks).
    """
    processor = csm.processor
    model = csm.model
    device = model.device

    # Setup the prompt
    conversation = [
        {
            "role": "0",
            "content": [{"type": "text", "text": reference_text}, {"type": "audio", "path": reference_audio_path}],
        },
        {"role": "0", "content": [{"type": "text", "text": test_text}]}
    ]

    import soundfile as sf
    import os
    audio_array, _ = sf.read(reference_audio_path)

    inputs = processor.apply_chat_template(
        conversation,
        tokenize=True,
        return_dict=True,
    )
    
    # Process audio
    audio_inputs = processor.feature_extractor(
        audio_array,
        sampling_rate=24000,
        return_tensors="pt"
    )
    inputs["input_values"] = audio_inputs["input_values"]
    
    # Calculate cutoffs
    audio_lengths = [len(audio_array)]
    batch_cutoffs = []
    curr_length = 0
    for length in audio_lengths:
        curr_length += length
        batch_cutoffs.append(curr_length)
    inputs["input_values_cutoffs"] = torch.tensor([batch_cutoffs])

    # Move to device and cast
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            if k == "input_values":
                inputs[k] = v.to(device=device, dtype=model.dtype)
            else:
                inputs[k] = v.to(device)

    # Data collection hooks
    collected_hiddens = []
    collected_targets = []

    original_generate = model.depth_decoder.generate

    def hooked_generate(*args, **kwargs):
        # kwargs will have 'input_ids' and 'backbone_last_hidden_state'
        h = kwargs.get('backbone_last_hidden_state')
        if h is not None:
            collected_hiddens.append(h.clone().detach().cpu())
        
        # Run actual generation
        out = original_generate(*args, **kwargs)
        
        # out is the output of depth_decoder (batch, 32)
        codebook_ids = out if isinstance(out, torch.Tensor) else out.sequences
        # remove the place holder in position 0
        codebook_ids = codebook_ids[:, 1:] 
        collected_targets.append(codebook_ids.clone().detach().cpu())
        
        return out

    model.depth_decoder.generate = hooked_generate

    with torch.no_grad():
        model.generate(
            **inputs,
            output_audio=False,
            do_sample=False,
            max_new_tokens=200
        )

    # Restore
    model.depth_decoder.generate = original_generate

    if not collected_hiddens:
        return None, None

    # Stack
    X = torch.cat(collected_hiddens, dim=0) # [N, 2048]
    Y = torch.cat(collected_targets, dim=0) # [N, 31]

    return X, Y

def train_jacobi_head():
    print("Loading CSM-1B...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Import locally
    from audio.model import CSMAudioGenerator
    csm = CSMAudioGenerator("sesame/csm-1b", device=device)
    
    # 1. Generate Distillation Data
    print("Generating synthetic distillation data...")
    test_phrases = [
        "This should be much faster.",
        "I am learning how to predict all codebooks at once.",
        "The quick brown fox jumps over the lazy dog.",
        "Jacobi iteration is a mathematical technique."
    ]
    
    all_X = []
    all_Y = []
    
    for phrase in test_phrases:
        print(f"Generating for phrase: '{phrase}'")
        X, Y = generate_distillation_data(csm, phrase)
        if X is not None:
            all_X.append(X)
            all_Y.append(Y)
            
    if not all_X:
        print("Failed to collect any data.")
        return
        
    X_train = torch.cat(all_X, dim=0).to(device, dtype=torch.float32)
    Y_train = torch.cat(all_Y, dim=0).to(device, dtype=torch.long)
    
    print(f"Collected {X_train.shape[0]} frames of distillation data.")
    print(f"Y_train shape: {Y_train.shape}")
    
    num_predict = 31
    Y_targets = Y_train[:, -num_predict:] # [N, 31]
    
    offsets = []
    for k in range(num_predict):
        val = Y_targets[0, k].item()
        offset = (val // 2048) * 2048
        offsets.append(offset)
    offsets = torch.tensor(offsets, device=device).view(1, num_predict)
    print(f"Detected offsets: {offsets}")
    
    Y_relative = Y_targets - offsets
    Y_relative = torch.clamp(Y_relative, 0, 2047) # Vocab size 2048
    
    head = JacobiRVQHead(hidden_dim=2048, num_residual_codebooks=num_predict, vocab_size=2048).to(device)
    optimizer = optim.AdamW(head.parameters(), lr=1e-3)
    
    # Add a sequence dimension for the head
    X_train = X_train.unsqueeze(1) # [N, 1, 2048]
    Y_relative = Y_relative.unsqueeze(1) # [N, 1, 30]
    
    print("Training JacobiRVQHead...")
    epochs = 150
    batch_size = 64
    
    head.train()
    for epoch in range(epochs):
        total_loss = 0
        permutation = torch.randperm(X_train.size()[0])
        
        for i in range(0, X_train.size()[0], batch_size):
            indices = permutation[i:i+batch_size]
            batch_x, batch_y = X_train[indices], Y_relative[indices]
            
            # [B, 1, 30, 2048]
            logits = head(batch_x)
            
            loss = 0.0
            decay_factor = 0.85
            
            for k in range(num_predict):
                layer_logits = logits[:, 0, k, :] # [B, 2048]
                layer_targets = batch_y[:, 0, k]  # [B]
                
                ce_loss = F.cross_entropy(layer_logits, layer_targets)
                weight = decay_factor ** k
                loss += weight * ce_loss
                
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/ (X_train.size()[0]/batch_size):.4f}")
            
    print("Training complete! Saving to checkpoints/jacobi_head.pt")
    import os
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(head.state_dict(), "checkpoints/jacobi_head.pt")
    
if __name__ == "__main__":
    train_jacobi_head()

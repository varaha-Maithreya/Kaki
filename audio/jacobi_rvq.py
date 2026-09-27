import torch
import torch.nn as nn
from tqdm import tqdm

class JacobiRVQDecoupler:
    def __init__(self, csm_model):
        self.model = csm_model
        self.W = None
        self.is_decoupled = False
        self.device = csm_model.device
        
        # Store original generate to restore if needed
        self.original_depth_generate = self.model.depth_decoder.generate

    def calibrate(self, text, speaker_id, processor, reference_audio_path=None, reference_text=None, num_frames=500):
        """
        Runs generation to collect pairs of (backbone_hidden, codebook_tokens).
        Then solves for a linear projection W that maps backbone_hidden -> codebook_tokens.
        """
        print(f"\n[Jacobi RVQ] Calibrating estimator over {num_frames} frames...")
        
        X_collect = []
        Y_collect = []
        
        # Hook depth_decoder.generate to collect data
        def calibration_hook(input_ids, backbone_last_hidden_state, **kwargs):
            # Run original generation
            outputs = self.original_depth_generate(
                input_ids=input_ids,
                backbone_last_hidden_state=backbone_last_hidden_state,
                **kwargs
            )
            
            # Extract generated tokens (skip the first which is input)
            codebook_ids = (outputs if isinstance(outputs, torch.Tensor) else outputs.sequences)
            predicted_tokens = codebook_ids[:, 1:].clone().detach() # Shape: [batch, 31]
            
            # Collect
            if len(X_collect) < num_frames:
                X_collect.append(backbone_last_hidden_state.clone().detach().cpu().float())
                Y_collect.append(predicted_tokens.cpu())
                
            return outputs
            
        self.model.depth_decoder.generate = calibration_hook
        
        # Format prompt
        import soundfile as sf
        import os
        import numpy as np
        
        conversation = []
        if reference_audio_path and os.path.exists(reference_audio_path):
            audio_array, _ = sf.read(reference_audio_path)
            msg = {"role": str(speaker_id), "content": []}
            if reference_text:
                msg["content"].append({"type": "text", "text": reference_text})
            msg["content"].append({"type": "audio", "path": audio_array})
            conversation.append(msg)
            
        conversation.append({"role": str(speaker_id), "content": [{"type": "text", "text": text}]})
        
        inputs = processor.apply_chat_template(
            conversation, tokenize=True, return_dict=True
        ).to(self.device)
        
        # Run generation just for calibration
        with torch.no_grad():
            self.model.generate(
                **inputs,
                audio_token_id=self.model.config.audio_token_id,
                audio_eos_token_id=self.model.config.audio_eos_token_id,
                max_new_tokens=num_frames, # Limit tokens to num_frames
            )
            
        # Restore original generate
        self.model.depth_decoder.generate = self.original_depth_generate
        
        print(f"[Jacobi RVQ] Collected {len(X_collect)} frames for calibration.")
        if len(X_collect) == 0:
            print("[Jacobi RVQ] Error: No frames collected!")
            return
            
        # Stack data
        X = torch.cat(X_collect, dim=0).to(self.device).float() # [N, 2048]
        Y = torch.cat(Y_collect, dim=0).to(self.device) # [N, 31]
        
        # CSM-1B uses offset tokens. Codebook i (1..31) is offset by i * 2048.
        # We subtract the offset so that each token is strictly 0..2047
        offsets = (torch.arange(1, 32, device=self.device) * 2048).view(1, 31)
        Y_relative = Y - offsets
        
        vocab_size = 2048
        # Ensure Y indices are within bounds (0 to 2047)
        Y_relative = torch.clamp(Y_relative, 0, vocab_size - 1)
        
        # One-hot encode Y_relative
        Y_onehot = torch.nn.functional.one_hot(Y_relative, num_classes=vocab_size).float() # [N, 31, 2048]
        Y_flat = Y_onehot.view(Y_relative.shape[0], -1) # [N, 31 * 2048]
        
        print("[Jacobi RVQ] Solving closed-form least squares (Ridge Regression)...")
        # Add small L2 regularization (Ridge) for stability
        lambda_reg = 0.1
        X_t_X = X.T @ X
        reg_matrix = lambda_reg * torch.eye(X.shape[1], device=self.device, dtype=torch.float32)
        
        # W = (X^T X + lambda I)^-1 X^T Y
        W = torch.linalg.solve(X_t_X + reg_matrix, X.T @ Y_flat)
        self.W = W.half() # Shape: [2048, 31 * 2048]
        
        print("[Jacobi RVQ] Calibration complete. Linear estimator ready.")
        
    def apply_decoupling(self):
        """
        Replaces depth_decoder.generate with our linear O(1) estimator.
        """
        if self.W is None:
            print("Must calibrate before applying decoupling.")
            return
            
        def decoupled_generate(input_ids, backbone_last_hidden_state, **kwargs):
            # Backbone state: [batch, hidden_size]
            batch_size = backbone_last_hidden_state.shape[0]
            
            # Predict logits: [batch, 31 * 2048]
            logits = backbone_last_hidden_state.half() @ self.W
            
            # Reshape to [batch, 31, 2048]
            logits = logits.view(batch_size, 31, 2048)
            
            # Argmax to get tokens (0..2047)
            predicted_tokens_relative = logits.argmax(dim=-1) # [batch, 31]
            
            # Add back offsets
            offsets = (torch.arange(1, 32, device=self.device) * 2048).view(1, 31)
            predicted_tokens = predicted_tokens_relative + offsets
            
            # The original depth decoder returns a tensor of shape [batch, 32] 
            # where the first token is the input_ids (from backbone)
            return torch.cat([input_ids, predicted_tokens], dim=1)
            
        self.model.depth_decoder.generate = decoupled_generate
        self.is_decoupled = True
        print("[Jacobi RVQ] Depth decoder bypassed. Running in O(1) parallel mode!")

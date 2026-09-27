"""
Jacobi RVQ Estimator for CSM-1B (Strategy 2).

Replaces the sequential depth decoder (31 autoregressive steps per frame)
with a single-step linear projection that estimates codebooks 1-31 from
the backbone's last hidden state.

Uses speculative verification: the linear estimate is verified against the
depth decoder in a single parallel forward pass, accepting matching tokens
and falling back to sequential generation only for mismatches.
"""
import os
import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple


class LinearRVQEstimator(nn.Module):
    """
    A lightweight linear model that predicts RVQ codebook tokens 1-31
    from the backbone's last hidden state + codebook 0 token.
    
    Architecture:
        Input:  backbone_hidden (2048) + codebook_0_embedding (2048) → 4096
        Output: 31 × 2051 logits (one distribution per codebook)
    
    This replaces 31 sequential depth decoder forward passes with
    a single matrix multiply.
    """
    
    def __init__(
        self,
        backbone_dim: int = 2048,
        num_codebooks: int = 31,  # codebooks 1-31
        codebook_vocab_size: int = 2051,
        hidden_dim: int = 2048,
    ):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.codebook_vocab_size = codebook_vocab_size
        
        # Project backbone hidden state to per-codebook logits
        # Two-layer projection for better accuracy while staying tiny
        self.projector = nn.Sequential(
            nn.Linear(backbone_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_codebooks * codebook_vocab_size, bias=False),
        )
        
        # Total params: 2048*2048 + 2048*(31*2051) ≈ 4.2M + 130M ≈ 134M
        # Still much smaller than running 31 sequential passes through 100M depth decoder
        # But more importantly: runs in a SINGLE forward pass
    
    def forward(self, backbone_hidden: torch.Tensor) -> torch.Tensor:
        """
        Args:
            backbone_hidden: [batch, 2048] - last hidden state from backbone
            
        Returns:
            logits: [batch, 31, 2051] - per-codebook logit distributions
        """
        batch_size = backbone_hidden.shape[0]
        raw = self.projector(backbone_hidden)  # [batch, 31 * 2051]
        return raw.view(batch_size, self.num_codebooks, self.codebook_vocab_size)
    
    def predict(self, backbone_hidden: torch.Tensor) -> torch.Tensor:
        """
        Predict codebook tokens 1-31 via argmax.
        
        Returns:
            tokens: [batch, 31] - predicted codebook token IDs
        """
        logits = self.forward(backbone_hidden)
        return logits.argmax(dim=-1)


class ReducedLinearRVQEstimator(nn.Module):
    """
    Memory-efficient variant that predicts each codebook independently 
    with small per-codebook heads. Much smaller than the full estimator.
    
    Total params: 2048 * 128 * 31 + 128 * 2051 * 31 ≈ 8M + 8M ≈ 16M
    """
    
    def __init__(
        self,
        backbone_dim: int = 2048,
        num_codebooks: int = 31,
        codebook_vocab_size: int = 2051,
        bottleneck_dim: int = 128,
    ):
        super().__init__()
        self.num_codebooks = num_codebooks
        self.codebook_vocab_size = codebook_vocab_size
        
        # Shared backbone projection
        self.backbone_proj = nn.Linear(backbone_dim, bottleneck_dim * num_codebooks, bias=False)
        
        # Per-codebook classification heads
        self.codebook_heads = nn.ModuleList([
            nn.Linear(bottleneck_dim, codebook_vocab_size, bias=False)
            for _ in range(num_codebooks)
        ])
    
    def forward(self, backbone_hidden: torch.Tensor) -> torch.Tensor:
        """
        Args:
            backbone_hidden: [batch, 2048]
        Returns:
            logits: [batch, 31, 2051]
        """
        batch_size = backbone_hidden.shape[0]
        projected = self.backbone_proj(backbone_hidden)  # [batch, 128 * 31]
        projected = projected.view(batch_size, self.num_codebooks, -1)  # [batch, 31, 128]
        
        logits = []
        for i, head in enumerate(self.codebook_heads):
            logits.append(head(projected[:, i, :]))  # [batch, 2051]
        
        return torch.stack(logits, dim=1)  # [batch, 31, 2051]
    
    def predict(self, backbone_hidden: torch.Tensor) -> torch.Tensor:
        logits = self.forward(backbone_hidden)
        return logits.argmax(dim=-1)


def train_estimator(
    calibration_dir: str = "calibration_data",
    output_path: str = "calibration_data/rvq_estimator.pt",
    use_reduced: bool = True,
    epochs: int = 100,
    lr: float = 1e-3,
    device: str = "cuda",
):
    """
    Train the linear RVQ estimator on collected calibration data.
    """
    print("=== Training Linear RVQ Estimator ===")
    
    # Load calibration data
    backbone_hiddens = torch.load(
        os.path.join(calibration_dir, "backbone_hiddens.pt"), 
        weights_only=True
    )  # [N, 2048]
    codebook_outputs = torch.load(
        os.path.join(calibration_dir, "codebook_outputs.pt"),
        weights_only=True
    )  # [N, 32]
    
    print(f"Calibration data: {backbone_hiddens.shape[0]} frames")
    print(f"Backbone hidden dim: {backbone_hiddens.shape[1]}")
    print(f"Codebook outputs shape: {codebook_outputs.shape}")
    
    # Target: codebooks 1-31 (skip codebook 0, which comes from backbone)
    target_codebooks = codebook_outputs[:, 1:].long()  # [N, 31]
    
    # Build estimator
    if use_reduced:
        estimator = ReducedLinearRVQEstimator(
            backbone_dim=backbone_hiddens.shape[1],
            num_codebooks=31,
            codebook_vocab_size=2051,
            bottleneck_dim=128,
        )
        print(f"Using ReducedLinearRVQEstimator (~16M params)")
    else:
        estimator = LinearRVQEstimator(
            backbone_dim=backbone_hiddens.shape[1],
            num_codebooks=31,
            codebook_vocab_size=2051,
        )
        print(f"Using LinearRVQEstimator (~134M params)")
    
    total_params = sum(p.numel() for p in estimator.parameters())
    print(f"Total parameters: {total_params:,}")
    
    estimator = estimator.to(device)
    backbone_hiddens = backbone_hiddens.to(device)
    target_codebooks = target_codebooks.to(device)
    
    optimizer = torch.optim.AdamW(estimator.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    best_accuracy = 0.0
    
    for epoch in range(epochs):
        estimator.train()
        
        # Forward pass
        logits = estimator(backbone_hiddens)  # [N, 31, 2051]
        
        # Reshape for cross-entropy: [N*31, 2051] vs [N*31]
        loss = criterion(
            logits.reshape(-1, 2051),
            target_codebooks.reshape(-1)
        )
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        # Evaluate accuracy
        if (epoch + 1) % 10 == 0 or epoch == 0:
            estimator.eval()
            with torch.no_grad():
                predicted = estimator.predict(backbone_hiddens)  # [N, 31]
                correct = (predicted == target_codebooks).float()
                
                overall_acc = correct.mean().item()
                per_codebook_acc = correct.mean(dim=0)  # [31]
                
                print(f"Epoch {epoch+1:4d} | Loss: {loss.item():.4f} | "
                      f"Overall Acc: {overall_acc:.4f} | "
                      f"CB1 Acc: {per_codebook_acc[0]:.4f} | "
                      f"CB16 Acc: {per_codebook_acc[15]:.4f} | "
                      f"CB31 Acc: {per_codebook_acc[-1]:.4f}")
                
                if overall_acc > best_accuracy:
                    best_accuracy = overall_acc
                    torch.save({
                        "model_state_dict": estimator.state_dict(),
                        "use_reduced": use_reduced,
                        "accuracy": overall_acc,
                        "per_codebook_accuracy": per_codebook_acc.cpu(),
                    }, output_path)
    
    print(f"\n=== Training Complete ===")
    print(f"Best overall accuracy: {best_accuracy:.4f}")
    print(f"Saved to: {output_path}")
    
    return estimator


if __name__ == "__main__":
    import sys
    if sys.stdout.encoding != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8')
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if not os.path.exists("calibration_data/backbone_hiddens.pt"):
        print("ERROR: No calibration data found. Run scripts/calibrate_rvq.py first.")
        sys.exit(1)
    
    train_estimator(device=device)

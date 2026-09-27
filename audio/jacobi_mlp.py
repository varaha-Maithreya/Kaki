import torch
import torch.nn as nn
import torch.nn.functional as F

class JacobiRVQHead(nn.Module):
    def __init__(self, hidden_dim=2048, num_residual_codebooks=30, vocab_size=2048):
        """
        A decoupled parallel head that bypasses the sequential depth decoder.
        Predicts codebooks 2..31 simultaneously from the LLaMA backbone's hidden state.
        
        Args:
            hidden_dim: The dimension of the LLaMA backbone hidden state (2048 for CSM-1B)
            num_residual_codebooks: Number of codebooks to predict (30 for codebooks 2..31)
            vocab_size: Vocabulary size per codebook (2048 for Encodec/Mimi)
        """
        super().__init__()
        self.num_codebooks = num_residual_codebooks
        self.vocab_size = vocab_size
        
        # Project backbone hidden state to intermediate dimension (hidden_dim * 2)
        # Then project to the distinct codebook distributions (30 * vocab_size)
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, num_residual_codebooks * vocab_size)
        )

    def forward(self, backbone_hidden_state):
        """
        backbone_hidden_state: [batch_size, seq_len, hidden_dim]
        Returns: [batch_size, seq_len, num_residual_codebooks, vocab_size]
        """
        B, T, _ = backbone_hidden_state.shape
        
        # [B, T, 30 * vocab_size]
        logits = self.trunk(backbone_hidden_state)
        
        # Reshape to distinct codebook dimensions
        # [B, T, 30, vocab_size]
        logits = logits.view(B, T, self.num_codebooks, self.vocab_size)
        return logits

import torch
import torch.nn as nn
from attention.self_attention import MultiHeadAttention


class FeedForward(nn.Module):
    """Position-wise MLP expanding hidden dimension by 4x with GELU non-linearity."""

    def __init__(self, n_embd: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Single GPT decoder block: Pre-LN Multi-Head Attention + Pre-LN FeedForward with residuals."""

    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, num_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Communication phase with residual stream
        x = x + self.attn(self.ln1(x))
        # Computation phase with residual stream
        x = x + self.ffwd(self.ln2(x))
        return x
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (used in Llama, Mistral, Gemma)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS along the last (channel) dimension in float32 for numerical stability
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).type_as(x) * self.weight


class SwiGLU(nn.Module):
    """Swish-Gated Linear Unit feed-forward network with parameter-matched hidden dim."""

    def __init__(self, n_embd: int, dropout: float = 0.1, multiple_of: int = 32):
        super().__init__()
        # Standard Llama scaling: (2/3) * 4 * n_embd, rounded up to nearest multiple_of
        hidden_dim = int(2 * (4 * n_embd) / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_val = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_val(x)
        return self.dropout(self.w_down(gated))
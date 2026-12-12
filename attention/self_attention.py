import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    """One head of causal scaled dot-product self-attention."""
    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.head_size = head_size
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # Causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_weights: bool = False) -> torch.Tensor:
        B, T, C = x.shape
        # Compute query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        # Compute attention scores ("affinities")
        scores = (q @ k.transpose(-2, -1)) * (self.head_size ** -0.5)

        # Apply the causal mask to the attention scores
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # Normalize the attention scores to probabilities
        weights = F.softmax(scores, dim=-1)
        weights_dropped = self.dropout(weights)

        # Compute the weighted average of the values
        out = weights_dropped @ v

        if return_weights:
            return out, weights
        return out


class MultiHeadAttention(nn.Module):
    """Multiple causal self-attention heads running in parallel."""

    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert n_embd % num_heads == 0, "n_embd must be divisible by num_heads"
        head_size = n_embd // num_heads

        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)]
        )
        # Output projection mixes information across all concatenated heads
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Concatenate head outputs along channel dimension: (B, T, num_heads * head_size)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
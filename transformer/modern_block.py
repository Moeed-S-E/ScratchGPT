import torch
import torch.nn as nn
from attention.rope_attention import RoPECausalSelfAttention
from transformer.modern_layers import RMSNorm, SwiGLU


class ModernTransformerBlock(nn.Module):
    """Llama/Mistral-style Pre-RMSNorm decoder block with RoPE attention, SwiGLU, and KV-cache."""

    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attn = RoPECausalSelfAttention(n_embd, num_heads, block_size, dropout)
        self.norm2 = RMSNorm(n_embd)
        self.ffwd = SwiGLU(n_embd, dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present_kv = self.attn(self.norm1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffwd(self.norm2(x))
        return x, present_kv
import torch
import torch.nn as nn
import torch.nn.functional as F
from attention.rope import apply_rope, precompute_rope_freqs


class RoPECausalSelfAttention(nn.Module):
    """
    Batched Multi-Head Causal Self-Attention with Rotary Position Embeddings (RoPE)
    and optional Key-Value (KV) caching for O(1)-per-step autoregressive decoding.
    """

    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert n_embd % num_heads == 0, "n_embd must be divisible by num_heads"
        self.n_embd = n_embd
        self.num_heads = num_heads
        self.head_dim = n_embd // num_heads
        self.block_size = block_size

        # Fused QKV projection + output projection (bias=False matches Llama/Mistral)
        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Precompute RoPE cos/sin tables & causal mask as non-trainable buffers
        cos, sin = precompute_rope_freqs(head_dim=self.head_dim, max_seq_len=block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size)), persistent=False
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """
        Args:
            x: Input tensor of shape (B, T, C)
            past_kv: Optional tuple (k_past, v_past), each of shape (B, n_head, T_past, head_dim)
            use_cache: If True, returns updated (k_cache, v_cache) alongside output
        Returns:
            out: Tensor of shape (B, T, C)
            present_kv: Updated (k, v) cache if use_cache=True, else None
        """
        B, T, C = x.shape
        pos_offset = past_kv[0].size(2) if past_kv is not None else 0
        assert pos_offset + T <= self.block_size, (
            f"Sequence length {pos_offset + T} exceeds max block_size {self.block_size}"
        )

        # 1. Project to Q, K, V and split into heads: (B, n_head, T, head_dim)
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. Apply RoPE using exact sequence offset (crucial before caching K!)
        q = apply_rope(q, self.rope_cos, self.rope_sin, pos_offset=pos_offset) # type: ignore
        k = apply_rope(k, self.rope_cos, self.rope_sin, pos_offset=pos_offset) # type: ignore

        # 3. Append current K, V to past cache if decoding incrementally
        if past_kv is not None:
            k_past, v_past = past_kv
            k = torch.cat([k_past, k], dim=2)  # (B, n_head, T_past + T, head_dim)
            v = torch.cat([v_past, v], dim=2)  # (B, n_head, T_past + T, head_dim)

        present_kv = (k, v) if use_cache else None
        T_total = k.size(2)

        # 4. Scaled dot-product attention: (B, n_head, T, T_total)
        scores = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)

        # Apply causal mask only when processing multiple new tokens (training or prompt prefill)
        if T > 1:
            mask = self.tril[pos_offset : pos_offset + T, :T_total] # type: ignore
            scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        # 5. Aggregate values and merge heads back to (B, T, C)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.out_proj(out))
        return out, present_kv
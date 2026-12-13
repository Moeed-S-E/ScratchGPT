import torch


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, base: float = 10000.0, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute cosine and sine rotation tables of shape (max_seq_len, head_dim // 2).
    """
    assert head_dim % 2 == 0, f"head_dim ({head_dim}) must be even for 2D rotary pairs."

    # 1. Compute inverse frequencies: theta_i = base^(-2i / head_dim)
    dim_indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (base ** (dim_indices / head_dim))  # Shape: (head_dim // 2,)

    # 2. Outer product with position indices m = [0, 1, ..., max_seq_len - 1]
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, inv_freq)  # Shape: (max_seq_len, head_dim // 2)

    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0
) -> torch.Tensor:
    """
    Apply 2D rotary position embeddings to Query or Key tensor `x`.

    Args:
        x: Tensor of shape (B, T, head_dim) or (B, n_head, T, head_dim)
        cos: Precomputed cosines of shape (max_seq_len, head_dim // 2)
        sin: Precomputed sines of shape (max_seq_len, head_dim // 2)
        pos_offset: Starting position index (used during Phase 3 KV-cache inference)
    Returns:
        Rotated tensor with identical shape and dtype to `x`.
    """
    T = x.size(-2)
    # Slice exact position window [pos_offset : pos_offset + T]
    cos_slice = cos[pos_offset : pos_offset + T]  # (T, head_dim // 2)
    sin_slice = sin[pos_offset : pos_offset + T]  # (T, head_dim // 2)

    # Reshape for broadcasting across batch (and optional head) dimensions
    while cos_slice.ndim < x.ndim:
        cos_slice = cos_slice.unsqueeze(0)
        sin_slice = sin_slice.unsqueeze(0)

    # Split last dimension into even (x1) and odd (x2) coordinate pairs
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]

    # Apply 2D rotation matrix: [x1*cos - x2*sin, x1*sin + x2*cos]
    rot_x1 = x1 * cos_slice - x2 * sin_slice
    rot_x2 = x1 * sin_slice + x2 * cos_slice

    # Interleave rotated pairs back to original head_dim
    out = torch.stack((rot_x1, rot_x2), dim=-1).flatten(-2)
    return out.type_as(x)
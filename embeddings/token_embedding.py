import torch
import torch.nn as nn

class GPTEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, n_embd: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.block_size = block_size

        # Token embeddings
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)

        # Positional embeddings
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.dropout = nn.Dropout(dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            idx: Integer tensor of token IDs with shape (B, T)
        Returns:
            Input representations with shape (B, T, C)
        """
        B, T = idx.shape
        assert T <= self.block_size, f"Sequence length {T} exceeds max block_size {self.block_size}"

        # Token embeddings: (B, T) -> (B, T, C)
        tok_emb = self.token_embedding_table(idx)

        # Positional embeddings: (T,) -> (T, C)
        positions = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.position_embedding_table(positions)

        # Broadcast pos_emb across batch dimension B and sum: (B, T, C)
        x = self.dropout(tok_emb + pos_emb)
        return x

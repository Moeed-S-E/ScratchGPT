from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from embeddings.token_embedding import GPTEmbeddings
from transformer.block import TransformerBlock


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1

class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # Embeddings
        self.embeddings = GPTEmbeddings(
            vocab_size=config.vocab_size,
            n_embd=config.n_embd,
            block_size=config.block_size,
            dropout=config.dropout,
        )

        # Stack of Transformer blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    n_embd=config.n_embd,
                    num_heads=config.n_head,
                    block_size=config.block_size,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            idx: Input token IDs of shape (B, T)
            targets: Optional shifted target token IDs of shape (B, T)
        Returns:
            logits: Raw unnormalized scores of shape (B, T, vocab_size)
            loss: Scalar cross-entropy loss if targets are provided, else None
        """
        x = self.embeddings(idx)      # (B, T, C)
        x = self.blocks(x)          # (B, T, C)
        x = self.ln_f(x)            # (B, T, C)
        logits = self.lm_head(x)    # (B, T, V)

        loss = None

        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        return logits, loss


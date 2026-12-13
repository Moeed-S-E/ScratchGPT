from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer.modern_block import ModernTransformerBlock
from transformer.modern_layers import RMSNorm


@dataclass
class GPTV4Config:
    vocab_size: int = 512
    block_size: int = 128
    n_embd: int = 128
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1


class ScratchGPTV4(nn.Module):
    def __init__(self, config: GPTV4Config):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                ModernTransformerBlock(
                    n_embd=config.n_embd,
                    num_heads=config.n_head,
                    block_size=config.block_size,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.norm_f = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying between input token embeddings and output LM projection
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ):
        x = self.drop(self.tok_emb(idx))  # (B, T, C) — no positional table needed!

        present_kvs = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, layer_present = block(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache:
                present_kvs.append(layer_present) # type: ignore

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    @torch.no_grad()
    def generate_cached(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int | None = 40,
    ) -> torch.Tensor:
        """Fast O(1)-per-step autoregressive decoding using per-layer KV-cache."""
        self.eval()
        block_size = self.config.block_size
        idx_cond = idx[:, -block_size:]

        # 1. Prefill prompt once to populate KV-cache across all layers
        logits, _, past_kvs = self(idx_cond, use_cache=True)

        for _ in range(max_new_tokens):
            step_logits = logits[:, -1, :] / temperature
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(step_logits, min(top_k, step_logits.size(-1)))
                step_logits[step_logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(step_logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)

            # Reset cache if total cached sequence reaches block_size limit
            if past_kvs[0][0].size(2) >= block_size:
                logits, _, past_kvs = self(idx[:, -block_size:], use_cache=True)
            else:
                # Feed ONLY the newly generated 1 token!
                logits, _, past_kvs = self(idx_next, past_kvs=past_kvs, use_cache=True)

        return idx
import torch
import torch.nn.functional as F
from model.gpt import GPT, GPTConfig


class TextGenerator:
    def __init__(self, model: GPT, device: str = "cpu"):
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, device: str = "cpu") -> "TextGenerator":
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        config = GPTConfig(**ckpt["config"])
        model = GPT(config)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint from step {ckpt['step']} (Val Loss: {ckpt['val_loss']:.4f})")
        return cls(model=model, device=device)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 300,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
    ) -> torch.Tensor:
        """
        Autoregressively generate new tokens given a conditioning context `idx` of shape (B, T).
        """
        assert temperature > 0.0, "Temperature must be strictly positive (> 0)."
        block_size = self.model.config.block_size

        for _ in range(max_new_tokens):
            # 1. Crop context to the last `block_size` tokens so positional embeddings stay in bounds
            idx_cond = idx[:, -block_size:]

            # 2. Forward pass to obtain logits for the final time step: (B, V)
            logits, _ = self.model(idx_cond)
            logits = logits[:, -1, :] / temperature

            # 3. Optional Top-K filtering
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # 4. Optional Top-P (Nucleus) filtering
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                # Mask tokens whose cumulative probability exceeds top_p (keep at least 1st token)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False

                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits[indices_to_remove] = float("-inf")

            # 5. Convert filtered logits to probabilities and sample next token
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # 6. Append sampled token to running sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
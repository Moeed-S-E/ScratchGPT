import os
import sys
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import TextDataset
from model.gpt import GPTConfig, GPT
from tokenizer.char_tokenizer import CharTokenizer
from transformer.block import TransformerBlock


class NoResidualBlock(TransformerBlock):
    """Ablated Transformer decoder block with skip/residual connections removed."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(self.ln1(x))
        x = self.ffwd(self.ln2(x))
        return x


def build_model(config: GPTConfig, use_residuals: bool) -> GPT:
    model = GPT(config)
    if not use_residuals:
        model.blocks = nn.Sequential(
            *[
                NoResidualBlock(
                    n_embd=config.n_embd,
                    num_heads=config.n_head,
                    block_size=config.block_size,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layer)
            ]
        )
        model.apply(model._init_weights)
    return model


@torch.no_grad()
def evaluate_val_loss(model: GPT, dataset: TextDataset, batch_size: int = 32, eval_iters: int = 20) -> float:
    model.eval()
    losses = torch.zeros(eval_iters)
    for k in range(eval_iters):
        x, y = dataset.get_batch("val", batch_size=batch_size)
        _, loss = model(x, y)
        losses[k] = loss.item()
    model.train()
    return losses.mean().item()


def run_residual_experiment():
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    configs = [
        {"name": "With Residuals (Baseline)", "use_residuals": True},
        {"name": "Without Residuals (Ablated)", "use_residuals": False},
    ]

    max_iters = 1500
    eval_interval = 150
    results = {}

    for cfg_item in configs:
        torch.manual_seed(42)
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=128,
            n_embd=128,
            n_head=4,
            n_layer=4,
            dropout=0.1,
        )
        dataset = TextDataset(data, block_size=config.block_size)
        model = build_model(config, use_residuals=cfg_item["use_residuals"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)

        steps, val_losses, emb_grad_norms = [], [], []
        print(f"\n{'=' * 65}\nRunning: {cfg_item['name']}\n{'=' * 65}")

        for step in range(max_iters + 1):
            if step % eval_interval == 0:
                v_loss = evaluate_val_loss(model, dataset)
                steps.append(step)
                val_losses.append(v_loss)
                print(f"Step {step:4d}/{max_iters} | Val Loss: {v_loss:.4f}")

            if step == max_iters:
                break

            xb, yb = dataset.get_batch("train", batch_size=32)
            _, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Measure gradient norm reaching the earliest layer (token embeddings)
            grad_norm = model.embeddings.token_embedding_table.weight.grad.norm().item() # type: ignore
            emb_grad_norms.append(grad_norm)

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        results[cfg_item["name"]] = {
            "steps": steps,
            "val_losses": val_losses,
            "grad_norms": emb_grad_norms,
            "best_val": min(val_losses),
            "mean_grad": sum(emb_grad_norms) / len(emb_grad_norms),
        }

    # Summary Table
    print("\n" + "=" * 72)
    print("ABLATION SUMMARY: RESIDUAL CONNECTIONS (4-LAYER TRANSFORMER)")
    print("=" * 72)
    print(f"{'Configuration':<30} | {'Best Val Loss':>13} | {'Mean Emb Grad Norm':>18}")
    print("-" * 72)
    for name, res in results.items():
        print(f"{name:<30} | {res['best_val']:>13.4f} | {res['mean_grad']:>18.6f}")

    # 2-Panel Plot: Validation Loss + Embedding Gradient Norm
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = {"With Residuals (Baseline)": "#1b9e77", "Without Residuals (Ablated)": "#e7298a"}

    for name, res in results.items():
        c = colors[name]
        ax1.plot(res["steps"], res["val_losses"], label=name, color=c, marker="o", linewidth=2)
        # Smooth gradient norms with a rolling window of 25 steps for readability
        gn = torch.tensor(res["grad_norms"])
        smooth_gn = gn.unfold(0, 25, 1).mean(dim=1).numpy()
        ax2.plot(range(len(smooth_gn)), smooth_gn, label=name, color=c, alpha=0.85)

    ax1.set_title("Validation Loss: With vs. Without Residuals")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Token Embedding Gradient Norm (Vanishing Gradient Proof)")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Gradient L2 Norm (25-step moving avg)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("experiments/ablation_residuals.png", dpi=150)
    print("\nSaved residual ablation chart to experiments/ablation_residuals.png")


if __name__ == "__main__":
    run_residual_experiment()
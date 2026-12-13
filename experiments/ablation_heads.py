import os
import sys
import time
import matplotlib.pyplot as plt
import torch

# Ensure project root is importable when running from experiments/ or root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import TextDataset
from model.gpt import GPTConfig, GPT
from tokenizer.char_tokenizer import CharTokenizer
from training.trainer import GPTTrainer


def run_head_experiment():
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Initialize tokenizer and dataset
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # Define model configurations for different head experiments
    experiments = [
        {"name": "Single-Head (1×128)", "n_head": 1},
        {"name": "Multi-Head  (4×32)", "n_head": 4},
    ]

    results = {}
    param_counts = {}

    for exp in experiments:
        torch.manual_seed(42)

        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=128,
            n_embd=128,
            n_head=exp["n_head"],
            n_layer=4,
            dropout=0.1,
        )
        dataset = TextDataset(data, block_size=config.block_size)
        model = GPT(config)

        total_params = sum(p.numel() for p in model.parameters())
        param_counts[exp["name"]] = total_params

        print(f"\n{'=' * 65}")
        print(f"Running {exp['name']} | Total Parameters: {total_params:,}")
        print(f"{'=' * 65}")

        start = time.time()
        trainer = GPTTrainer(
            model=model,
            dataset=dataset,
            batch_size=32,
            max_iters=2000,
            eval_interval=200,
            eval_iters=25,
            max_lr=5e-4,
            min_lr=5e-5,
            warmup_iters=100,
            checkpoint_path=f"checkpoints/ablation_head_{exp['n_head']}.pt",
            device="cpu",
        )
        history = trainer.train()
        elapsed = time.time() - start

        results[exp["name"]] = {
            "history": history,
            "best_val": min(history["val_loss"]),
            "final_train": history["train_loss"][-1],
            "final_val": history["val_loss"][-1],
            "time_sec": elapsed,
            "params": total_params,
        }


    # Verify strict parameter parity between 1x128 and 4x32
    counts = list(param_counts.values())
    assert counts[0] == counts[1], f"Parameter mismatch: {param_counts}"

    # Print markdown-ready summary table
    print("\n" + "=" * 75)
    print("ABLATION SUMMARY: SINGLE-HEAD (1×128) VS. MULTI-HEAD (4×32)")
    print("=" * 75)
    print(f"{'Configuration':<22} | {'Params':>9} | {'Final Train':>11} | {'Best Val':>9} | {'Time':>7}")
    print("-" * 75)
    for name, res in results.items():
        print(
            f"{name:<22} | {res['params']:>9,} | {res['final_train']:>11.4f} | "
            f"{res['best_val']:>9.4f} | {res['time_sec']:>6.1f}s"
        )

    diff = results["Single-Head (1×128)"]["best_val"] - results["Multi-Head  (4×32)"]["best_val"]
    print(f"\nValidation Loss Improvement from Multi-Head Attention: {diff:+.4f} nats")

    # Plot side-by-side validation & training curves
    plt.figure(figsize=(9, 5))
    colors = {"Single-Head (1×128)": "#d95f02", "Multi-Head  (4×32)": "#1b9e77"}

    for name, res in results.items():
        h = res["history"]
        c = colors[name]
        plt.plot(h["step"], h["val_loss"], label=f"{name} — Val Loss", color=c, marker="o", linewidth=2)
        plt.plot(h["step"], h["train_loss"], label=f"{name} — Train Loss", color=c, linestyle="--", alpha=0.6)

    plt.title("Ablation Study: Single-Head (1×128) vs. Multi-Head (4×32) at Equal Parameters")
    plt.xlabel("Training Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("experiments/ablation_heads.png", dpi=150)
    print("Saved comparison chart to experiments/ablation_heads.png")



if __name__ == "__main__":
    run_head_experiment()
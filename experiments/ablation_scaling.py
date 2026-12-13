import os
import sys
import time
import matplotlib.pyplot as plt
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import TextDataset
from model.gpt import GPTConfig, GPT
from tokenizer.char_tokenizer import CharTokenizer
from training.trainer import GPTTrainer


def run_single_config(
    data: torch.Tensor,
    vocab_size: int,
    block_size: int,
    n_layer: int,
    max_iters: int = 1500,
    eval_interval: int = 250,
) -> dict:
    torch.manual_seed(42)
    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_embd=128,
        n_head=4,
        n_layer=n_layer,
        dropout=0.1,
    )
    dataset = TextDataset(data, block_size=block_size)
    model = GPT(config)
    total_params = sum(p.numel() for p in model.parameters())

    ckpt_name = f"checkpoints/scaling_ctx{block_size}_L{n_layer}.pt"
    start = time.time()
    trainer = GPTTrainer(
        model=model,
        dataset=dataset,
        batch_size=32,
        max_iters=max_iters,
        eval_interval=eval_interval,
        eval_iters=25,
        max_lr=5e-4,
        min_lr=5e-5,
        warmup_iters=100,
        checkpoint_path=ckpt_name,
        device="cpu",
    )
    history = trainer.train()
    elapsed = time.time() - start

    return {
        "block_size": block_size,
        "n_layer": n_layer,
        "params": total_params,
        "best_val": min(history["val_loss"]),
        "final_train": history["train_loss"][-1],
        "time_sec": elapsed,
        "history": history,
    }


def run_scaling_experiments():
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    # --- Sweep 1: Context Length Scaling (Fixed n_layer = 4) ---
    ctx_sizes = [32, 64, 128]
    ctx_results = {}
    for ctx in ctx_sizes:
        print(f"\n{'=' * 65}\n[Sweep 1: Context Length] block_size={ctx}, n_layer=4\n{'=' * 65}")
        ctx_results[ctx] = run_single_config(data, tokenizer.vocab_size, block_size=ctx, n_layer=4)

    # --- Sweep 2: Depth Scaling (Fixed block_size = 128) ---
    # Reuse (block_size=128, n_layer=4) from Sweep 1 so we don't train it twice!
    layer_counts = [1, 2, 4]
    depth_results = {}
    for layers in layer_counts:
        if layers == 4:
            depth_results[4] = ctx_results[128]
            continue
        print(f"\n{'=' * 65}\n[Sweep 2: Model Depth] block_size=128, n_layer={layers}\n{'=' * 65}")
        depth_results[layers] = run_single_config(data, tokenizer.vocab_size, block_size=128, n_layer=layers)

    # --- Print Summary Tables ---
    print("\n" + "=" * 75)
    print("SCALING STUDY A: CONTEXT LENGTH (Fixed n_layer=4, n_embd=128)")
    print("=" * 75)
    print(f"{'Context (block_size)':<22} | {'Params':>9} | {'Final Train':>11} | {'Best Val':>9} | {'Time':>7}")
    print("-" * 75)
    for ctx in ctx_sizes:
        r = ctx_results[ctx]
        print(
            f"{ctx:<22} | {r['params']:>9,} | {r['final_train']:>11.4f} | "
            f"{r['best_val']:>9.4f} | {r['time_sec']:>6.1f}s"
        )

    print("\n" + "=" * 75)
    print("SCALING STUDY B: TRANSFORMER DEPTH (Fixed block_size=128, n_embd=128)")
    print("=" * 75)
    print(f"{'Depth (n_layer)':<22} | {'Params':>9} | {'Final Train':>11} | {'Best Val':>9} | {'Time':>7}")
    print("-" * 75)
    for layers in layer_counts:
        r = depth_results[layers]
        print(
            f"{layers:<22} | {r['params']:>9,} | {r['final_train']:>11.4f} | "
            f"{r['best_val']:>9.4f} | {r['time_sec']:>6.1f}s"
        )

    # --- 2-Panel Visualization ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ctx_colors = {32: "#d95f02", 64: "#7570b3", 128: "#1b9e77"}
    for ctx in ctx_sizes:
        h = ctx_results[ctx]["history"]
        ax1.plot(
            h["step"],
            h["val_loss"],
            label=f"block_size={ctx} (best={ctx_results[ctx]['best_val']:.3f})",
            color=ctx_colors[ctx],
            marker="o",
            linewidth=2,
        )
    ax1.set_title("Context Window Scaling (Fixed 4 Layers)")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation Cross-Entropy Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    depth_colors = {1: "#e7298a", 2: "#66a61e", 4: "#1b9e77"}
    for layers in layer_counts:
        h = depth_results[layers]["history"]
        ax2.plot(
            h["step"],
            h["val_loss"],
            label=f"n_layer={layers} ({depth_results[layers]['params'] // 1000}K params)",
            color=depth_colors[layers],
            marker="s",
            linewidth=2,
        )
    ax2.set_title("Transformer Depth Scaling (Fixed Context=128)")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Validation Cross-Entropy Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("experiments/ablation_scaling.png", dpi=150)
    print("\nSaved scaling study chart to experiments/ablation_scaling.png")


if __name__ == "__main__":
    run_scaling_experiments()
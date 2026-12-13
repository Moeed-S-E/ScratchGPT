import math
import os
import sys
from collections import Counter

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.gpt import GPTConfig, GPT
from model.gpt_v4 import GPTV4Config, ScratchGPTV4
from tokenizer.bpe_tokenizer import BPETokenizer
from tokenizer.char_tokenizer import CharTokenizer


def load_model_and_tokenizer():
    """Load V4 (if trained) or fall back to V1 checkpoint."""
    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    v4_ckpt = "checkpoints/gpt_v4.pt"
    v1_ckpt = "checkpoints/gpt_v1.pt"

    if os.path.exists(v4_ckpt):
        ckpt = torch.load(v4_ckpt, map_location="cpu", weights_only=True)
        cfg = GPTV4Config(**ckpt["config"])
        model = ScratchGPTV4(cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        tok = BPETokenizer.load("tokenizer/bpe_512.json") if cfg.vocab_size == 512 else CharTokenizer(text)
        return model, tok, f"V4 RoPE (vocab={cfg.vv4_path = "checkpoints/gpt_v4.pt" if os.path.exists("checkpoints/gpt_v4.pt") else "checkpoints/scratch_gpt_v4.pt"  # type: ignore
    candidates = [
        ("V1 Char", "checkpoints/gpt_v1.pt", False),
        ("V2 BPE", "checkpoints/gpt_v2.pt", False),
        ("V3 Byte", "checkpoints/gpt_v3.pt", False),
        ("V4 RoPE", v4_path, True),
    ]ocab_size})", True

    ckpt = torch.load(v1_ckpt, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, CharTokenizer(text), "V1 Char (vocab=65)", False


@torch.no_grad()
def sample_with_entropy(
    model,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    is_v4: bool,
) -> tuple[list[int], float]:
    """Generate tokens while tracking average post-filter Shannon entropy (in nats)."""
    idx = prompt_ids.clone()
    block_size = model.config.block_size
    entropies = []

    past_kvs = None
    if is_v4:
        logits, _, past_kvs = model(idx[:, -block_size:], use_cache=True)

    for _ in range(max_new_tokens):
        if is_v4:
            step_logits = logits[:, -1, :]
        else:
            step_logits, _ = model(idx[:, -block_size:])
            step_logits = step_logits[:, -1, :]

        if temperature == 0.0:
            # Greedy decoding (deterministic argmax)
            idx_next = torch.argmax(step_logits, dim=-1, keepdim=True)
            entropies.append(0.0)
        else:
            scaled = step_logits / temperature

            if top_k is not None and top_k > 0:
                v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                scaled[scaled < v[:, [-1]]] = float("-inf")

            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                scaled[remove.scatter(1, sorted_indices, remove)] = float("-inf")

            probs = F.softmax(scaled, dim=-1)
            # Shannon entropy H = -sum(p * log(p)) over non-zero probabilities
            valid_p = probs[probs > 0]
            entropies.append(-(valid_p * valid_p.log()).sum().item())
            idx_next = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, idx_next), dim=1)

        if is_v4:
            if past_kvs[0][0].size(2) >= block_size: # type: ignore
                logits, _, past_kvs = model(idx[:, -block_size:], use_cache=True)
            else:
                logits, _, past_kvs = model(idx_next, past_kvs=past_kvs, use_cache=True)

    generated_only = idx[0, prompt_ids.size(1) :].tolist()
    return generated_only, sum(entropies) / len(entropies)


def compute_text_metrics(text: str) -> dict:
    """Measure word-level Distinct-1, Distinct-2, and Trigram Repetition Rate."""
    words = text.split()
    if len(words) < 3:
        return {"distinct_1": 0.0, "distinct_2": 0.0, "rep_3gram": 0.0}

    unigrams = words
    bigrams = list(zip(words, words[1:]))
    trigrams = list(zip(words, words[1:], words[2:]))

    distinct_1 = len(set(unigrams)) / len(unigrams)
    distinct_2 = len(set(bigrams)) / len(bigrams)
    rep_3gram = 1.0 - (len(set(trigrams)) / len(trigrams))
    return {"distinct_1": distinct_1, "distinct_2": distinct_2, "rep_3gram": rep_3gram}


def run_sampling_ablation():
    model, tokenizer, model_label, is_v4 = load_model_and_tokenizer()
    prompt = "FIRST CITIZEN:\nBefore we proceed any further, "
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

    strategies = [
        {"name": "Greedy (T=0.0)", "T": 0.0, "K": None, "P": None},
        {"name": "Conservative (T=0.5, K=20)", "T": 0.5, "K": 20, "P": None},
        {"name": "Balanced (T=0.8, K=40, P=0.9)", "T": 0.8, "K": 40, "P": 0.90},
        {"name": "Nucleus-Only (T=0.9, P=0.92)", "T": 0.9, "K": None, "P": 0.92},
        {"name": "Creative (T=1.1, P=0.95)", "T": 1.1, "K": None, "P": 0.95},
        {"name": "Unfiltered High-T (T=1.3)", "T": 1.3, "K": None, "P": None},
    ]

    num_seeds = 3
    gen_tokens = 250
    summary = []

    print(f"Running Sampling Trade-Off Study on {model_label} ({num_seeds} seeds × {gen_tokens} tokens)...\n")

    for s in strategies:
        d1_list, d2_list, rep_list, ent_list = [], [], [], []
        sample_preview = ""

        for seed in range(num_seeds):
            torch.manual_seed(100 + seed)
            gen_ids, mean_ent = sample_with_entropy(
                model=model,
                prompt_ids=prompt_ids,
                max_new_tokens=gen_tokens,
                temperature=s["T"],
                top_k=s["K"],
                top_p=s["P"],
                is_v4=is_v4,
            )
            decoded = tokenizer.decode(gen_ids)
            metrics = compute_text_metrics(decoded)

            d1_list.append(metrics["distinct_1"])
            d2_list.append(metrics["distinct_2"])
            rep_list.append(metrics["rep_3gram"])
            ent_list.append(mean_ent)
            if seed == 0:
                sample_preview = decoded[:140].replace("\n", " ")

        summary.append(
            {
                "name": s["name"],
                "entropy": sum(ent_list) / num_seeds,
                "distinct_1": sum(d1_list) / num_seeds,
                "distinct_2": sum(d2_list) / num_seeds,
                "rep_3gram": sum(rep_list) / num_seeds,
                "preview": sample_preview,
            }
        )

    # Print Markdown Summary Table
    print("=" * 92)
    print(f"SAMPLING TRADE-OFFS ({model_label})")
    print("=" * 92)
    print(f"{'Strategy':<30} | {'Entropy':>8} | {'Distinct-1':>10} | {'Distinct-2':>10} | {'3-Gram Rep':>10}")
    print("-" * 92)
    for row in summary:
        print(
            f"{row['name']:<30} | {row['entropy']:>8.3f} | {row['distinct_1']:>10.3f} | "
            f"{row['distinct_2']:>10.3f} | {row['rep_3gram']*100:>9.1f}%"
        )

    print("\n--- Qualitative Snippets (Seed 0) ---")
    for row in summary:
        print(f"[{row['name']}] -> {row['preview']}...")

    # Plot 2-Panel Trade-Off Chart
    names = [r["name"].split(" (")[0] for r in summary]
    d2_vals = [r["distinct_2"] for r in summary]
    rep_vals = [r["rep_3gram"] * 100 for r in summary]
    ent_vals = [r["entropy"] for r in summary]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    x = range(len(names))
    ax1.bar([i - 0.18 for i in x], d2_vals, width=0.36, label="Distinct-2 (Diversity ↑)", color="#0F5C46")
    ax1_twin = ax1.twinx()
    ax1_twin.bar([i + 0.18 for i in x], rep_vals, width=0.36, label="3-Gram Repetition % (↓)", color="#D95F02")

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylabel("Distinct-2 Score", color="#0F5C46")
    ax1_twin.set_ylabel("3-Gram Repetition (%)", color="#D95F02")
    ax1.set_title("Diversity vs. Repetition Across Decoding Regimes")
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.plot(ent_vals, d2_vals, marker="o", linewidth=2, color="#0F5C46")
    for i, label in enumerate(names):
        ax2.annotate(label, (ent_vals[i], d2_vals[i]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax2.set_title("Shannon Entropy vs. Lexical Diversity")
    ax2.set_xlabel("Mean Step Entropy (nats)")
    ax2.set_ylabel("Distinct-2 Score")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("experiments/ablation_sampling.png", dpi=150)
    print("\nSaved sampling trade-off chart to experiments/ablation_sampling.png")


if __name__ == "__main__":
    run_sampling_ablation()
import os
import time
import matplotlib.pyplot as plt
import torch

from data.dataset import TextDataset
from model.gpt_v4 import GPTV4Config, ScratchGPTV4
from tokenizer.bpe_tokenizer import BPETokenizer
from tokenizer.char_tokenizer import CharTokenizer
from training.trainer import GPTTrainer

torch.manual_seed(42)

# 1. Load dataset & tokenizer (uses BPE-512 if trained in V2, else CharTokenizer)
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

BPE_PATH = "tokenizer/bpe_512.json"
if os.path.exists(BPE_PATH):
    tokenizer = BPETokenizer.load(BPE_PATH)
    tok_label = f"BPE-{tokenizer.vocab_size}"
else:
    tokenizer = CharTokenizer(text)
    tok_label = f"Char-{tokenizer.vocab_size}"

data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

# 2. Initialize ScratchGPT V4 (RMSNorm + SwiGLU + RoPE + Tied Embeddings)
config = GPTV4Config(
    vocab_size=tokenizer.vocab_size,
    block_size=128,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1,
)
dataset = TextDataset(data, block_size=config.block_size)
model = ScratchGPTV4(config)

total_params = sum(p.numel() for p in model.parameters())
print(f"ScratchGPT V4 ({tok_label}) initialized | Parameters: {total_params:,}")

# 3. Train V4
trainer = GPTTrainer(
    model=model, # type: ignore
    dataset=dataset,
    batch_size=32,
    max_iters=2500,
    eval_interval=250,
    eval_iters=25,
    max_lr=5e-4,
    min_lr=5e-5,
    warmup_iters=100,
    checkpoint_path="checkpoints/gpt_v4.pt",
    device="cpu",
)
history = trainer.train()

# 4. Benchmark KV-Cache Speedup (120 tokens generated on CPU)
prompt = torch.tensor([tokenizer.encode("FIRST CITIZEN:\n")], dtype=torch.long)
GEN_TOKENS = 120

# Warmup run
_ = model.generate_cached(prompt.clone(), max_new_tokens=10)

# Timed KV-Cached generation
t0 = time.perf_counter()
out_cached = model.generate_cached(prompt.clone(), max_new_tokens=GEN_TOKENS, temperature=0.8, top_k=40)
cached_time = time.perf_counter() - t0

# Timed Uncached (full recompute) generation
model.eval()
t0 = time.perf_counter()
idx_uncached = prompt.clone()
with torch.no_grad():
    for _ in range(GEN_TOKENS):
        logits, _ = model(idx_uncached[:, -config.block_size :])
        next_tok = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        idx_uncached = torch.cat([idx_uncached, next_tok], dim=1)
uncached_time = time.perf_counter() - t0

print(f"\n{'=' * 60}")
print("KV-CACHE INFERENCE BENCHMARK (Ryzen 5 CPU)")
print(f"{'=' * 60}")
print(f"Without KV-Cache: {GEN_TOKENS / uncached_time:6.1f} tokens/sec ({uncached_time:.3f}s)")
print(f"With KV-Cache:    {GEN_TOKENS / cached_time:6.1f} tokens/sec ({cached_time:.3f}s)")
print(f"Speedup Factor:   {uncached_time / cached_time:.2f}x faster")

print(f"\n--- Sample V4 Output ---\n{tokenizer.decode(out_cached[0].tolist())}")

# 5. Save V4 loss curve
plt.figure(figsize=(8, 5))
plt.plot(history["step"], history["train_loss"], label="V4 Train Loss", marker="o")
plt.plot(history["step"], history["val_loss"], label="V4 Validation Loss", marker="s")
plt.title(f"ScratchGPT V4 (RMSNorm + SwiGLU + RoPE, {tok_label}) — Loss Curve")
plt.xlabel("Training Step")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("experiments/v4_loss_curve.png", dpi=150)
print("Saved V4 loss curve to experiments/v4_loss_curve.png")
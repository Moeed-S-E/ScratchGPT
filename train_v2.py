import os
import matplotlib.pyplot as plt
import torch

from data.dataset import TextDataset
from model.gpt import GPTConfig, GPT
from tokenizer.bpe_tokenizer import BPETokenizer
from training.trainer import GPTTrainer

torch.manual_seed(42)

# 1. Load Tiny Shakespeare
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2. Train or load 512-token BPE subword tokenizer
BPE_PATH = "tokenizer/bpe_512.json"
bpe = BPETokenizer()
if os.path.exists(BPE_PATH):
    bpe = BPETokenizer.load(BPE_PATH)
    print(f"Loaded cached BPE tokenizer (vocab_size={bpe.vocab_size})")
else:
    print("Training 512-token BPE subword tokenizer from scratch...")
    bpe.train(text, target_vocab_size=512, verbose=True)
    bpe.save(BPE_PATH)

# 3. Verify lossless round-trip & measure compression ratio vs V1
sample = "FIRST CITIZEN:\nBefore we proceed any further, hear me speak."
encoded_sample = bpe.encode(sample)
assert bpe.decode(encoded_sample) == sample, "BPE round-trip mismatch!"

data = torch.tensor(bpe.encode(text), dtype=torch.long)
compression_ratio = len(text) / len(data)
print(f"\nV1 Character Tokens: {len(text):,}")
print(f"V2 BPE Tokens:       {len(data):,}")
print(f"Compression Ratio:   {compression_ratio:.2f}x (128 tokens now span ~{int(128 * compression_ratio)} chars!)")
print(f"Sample subwords:     {[bpe.vocab[i] for i in encoded_sample[:12]]}\n")

# 4. Initialize GPT V2 (vocab_size=512 instead of 65; ~931K params)
config = GPTConfig(
    vocab_size=bpe.vocab_size,
    block_size=128,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1,
)
dataset = TextDataset(data, block_size=config.block_size)
model = GPT(config)

# 5. Train V2 and save separate checkpoint + loss curve
trainer = GPTTrainer(
    model=model,
    dataset=dataset,
    batch_size=32,
    max_iters=2500,
    eval_interval=250,
    eval_iters=25,
    max_lr=5e-4,
    min_lr=5e-5,
    warmup_iters=100,
    checkpoint_path="checkpoints/gpt_v2.pt",
    device="cpu",
)
history = trainer.train()

plt.figure(figsize=(8, 5))
plt.plot(history["step"], history["train_loss"], label="V2 Train Loss", marker="o")
plt.plot(history["step"], history["val_loss"], label="V2 Validation Loss", marker="s")
plt.title("GPT V2 (BPE Subword, Vocab=512) - Training & Validation Loss")
plt.xlabel("Training Step")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("experiments/v2_loss_curve.png", dpi=150)
print("Saved V2 loss curve to experiments/v2_loss_curve.png")
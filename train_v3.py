import math
import matplotlib.pyplot as plt
import torch

from data.dataset import TextDataset
from model.gpt import GPTConfig, GPT
from tokenizer.byte_tokenizer import ByteTokenizer
from training.trainer import GPTTrainer

torch.manual_seed(42)

# 1. Load Tiny Shakespeare
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 2. Initialize universal UTF-8 ByteTokenizer (vocab_size = 256)
tokenizer = ByteTokenizer()

# Verify universal UTF-8 handling (even symbols/Unicode never seen in Shakespeare!)
unseen_sample = "FIRST CITIZEN — café ☕ & Shakespeare!"
assert tokenizer.decode(tokenizer.encode(unseen_sample)) == unseen_sample
print(f"ByteTokenizer verified | Vocab size: {tokenizer.vocab_size} (handles arbitrary UTF-8)")

data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
print(f"Encoded corpus length: {len(data):,} bytes")

# 3. Configure GPT V3 (~866K parameters)
config = GPTConfig(
    vocab_size=tokenizer.vocab_size,  # 256
    block_size=128,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1,
)
dataset = TextDataset(data, block_size=config.block_size)
model = GPT(config)

# 4. Train V3 on CPU and save separate checkpoint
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
    checkpoint_path="checkpoints/gpt_v3.pt",
    device="cpu",
)
history = trainer.train()

# Report final Bits-Per-Byte (BPB = Cross-Entropy Loss / ln(2))
final_val_loss = history["val_loss"][-1]
final_bpb = final_val_loss / math.log(2)
print(f"V3 Final Val Loss: {final_val_loss:.4f} nats | Bits-Per-Byte (BPB): {final_bpb:.4f} bits/byte")

# 5. Export V3 loss curve
plt.figure(figsize=(8, 5))
plt.plot(history["step"], history["train_loss"], label="V3 Train Loss", marker="o")
plt.plot(history["step"], history["val_loss"], label="V3 Validation Loss", marker="s")
plt.axhline(math.log(256), color="gray", linestyle="--", label="Untrained Byte Baseline (5.55)")
plt.title("GPT V3 (UTF-8 Byte-Level, Vocab=256) - Training & Validation Loss")
plt.xlabel("Training Step")
plt.ylabel("Cross-Entropy Loss (nats)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("experiments/v3_loss_curve.png", dpi=150)
print("Saved V3 loss curve to experiments/v3_loss_curve.png")
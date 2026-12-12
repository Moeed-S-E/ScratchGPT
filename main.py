import matplotlib.pyplot as plt
import torch
from tokenizer.char_tokenizer import CharTokenizer
from data.dataset import TextDataset
from model.gpt import GPT, GPTConfig
from training.trainer import GPTTrainer

torch.manual_seed(42)

# Load dataset & tokenizer
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharTokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

# Define GPT model configuration and initialize model
config = GPTConfig(
    vocab_size=tokenizer.vocab_size,
    block_size=128,
    n_embd=128,
    n_head=4,
    n_layer=4,
    dropout=0.1,
)
dataset = TextDataset(data, block_size=config.block_size)
model = GPT(config)

# Initialize GPTTrainer and train the model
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
    checkpoint_path="checkpoints/gpt_v1.pt",
    device="cpu",
)
history = trainer.train()

# Save Train vs. Validation loss curve for your portfolio
plt.figure(figsize=(8, 5))
plt.plot(history["step"], history["train_loss"], label="Train Loss", marker="o")
plt.plot(history["step"], history["val_loss"], label="Validation Loss", marker="s")
plt.title("GPT V1 (Tiny Shakespeare) - Training & Validation Loss")
plt.xlabel("Training Step")
plt.ylabel("Cross-Entropy Loss")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("experiments/v1_loss_curve.png", dpi=150)
print("Saved loss curve to experiments/v1_loss_curve.png")
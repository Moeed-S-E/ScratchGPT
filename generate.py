import torch
from tokenizer.char_tokenizer import CharTokenizer
from generation.sampler import TextGenerator

torch.manual_seed(42)

# 1. Load vocabulary
with open("data/input.txt", "r", encoding="utf-8") as f:
    text = f.read()
tokenizer = CharTokenizer(text)

# 2. Load trained GPT V1 checkpoint
generator = TextGenerator.from_checkpoint("checkpoints/gpt_v1.pt", device="cpu")

# 3. Prompt the model
prompt = "FIRST CITIZEN:\n"
prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)

settings = [
    ("Conservative (T=0.6, Top-K=20, Top-P=0.85)", 0.6, 20, 0.85),
    ("Balanced     (T=0.8, Top-K=40, Top-P=0.90)", 0.8, 40, 0.90),
    ("Creative     (T=1.1, Top-K=None, Top-P=0.95)", 1.1, None, 0.95),
]

for label, temp, k, p in settings:
    print(f"\n{'=' * 60}\n{label}\n{'=' * 60}")
    out_ids = generator.generate(
        prompt_ids.clone(),
        max_new_tokens=250,
        temperature=temp,
        top_k=k,
        top_p=p,
    )
    print(tokenizer.decode(out_ids[0].tolist()))
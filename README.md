<div align="center">

# ScratchGPT

**A GPT built from the matrix math up, then upgraded piece by piece into a modern decoder.**

![Python](https://img.shields.io/badge/Python-161616?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-0F5C46?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-161616?style=flat-square&logo=streamlit&logoColor=white)
![Training](https://img.shields.io/badge/Training-CPU_only-0F5C46?style=flat-square)

[Evolution](#evolution-v1--v4) · [Architecture](#architecture) · [Math](#core-math) · [Results](#model-configuration) · [Quickstart](#quickstart)

</div>

---

ScratchGPT is a decoder-only Transformer written in **PyTorch** without high-level `transformers` abstractions. Attention, tokenizers, sampling and the KV-cache are implemented in the project, so each can be read, changed and measured.

**Highlights**

- **Four versions** that move from character tokens to RoPE, RMSNorm and SwiGLU.
- **Three tokenizers:** character, Byte-Pair Encoding and UTF-8 bytes.
- **Small enough to inspect:** under 1M parameters for V1–V3, trained on a laptop CPU.
- **Interactive app** for generation, tokenization, attention heatmaps and loss curves.

---

## Evolution: V1 → V4

| | V1 | V2 | V3 | V4 |
| --- | --- | --- | --- | --- |
| **Tokenizer** | Character (65) | BPE subword (512) | UTF-8 byte (256) | BPE (512) or character (65) |
| **Positions** | Learned | Learned | Learned | RoPE |
| **Normalization** | LayerNorm | LayerNorm | LayerNorm | RMSNorm |
| **Attention** | 4 separate heads | 4 separate heads | 4 separate heads | Fused QKV + KV-cache |
| **Feed-forward** | GELU, 128→512→128 | GELU, 128→512→128 | GELU, 128→512→128 | SwiGLU, 128→352→128 |
| **LM head** | Independent | Independent | Independent | Weight-tied |
| **Checkpoint** | `gpt_v1.pt` | `gpt_v2.pt` | `gpt_v3.pt` | `gpt_v4.pt` |

---

```mermaid
flowchart LR
    V1["V1<br/>Characters"] -->|compress text| V2["V2<br/>BPE subwords"]
    V2 -->|cover any text| V3["V3<br/>UTF-8 bytes"]
    V3 -->|modernise the block| V4["V4<br/>RoPE · RMSNorm<br/>SwiGLU · KV-cache"]
```

### Why each step

| Step | Problem | Change | Trade-off |
| --- | --- | --- | --- |
| V1 → V2 | A 128-character window holds very little text | Merge frequent pairs into subwords | Larger embedding and output layers |
| V2 → V3 | Unseen characters can't be encoded | Use the 256 possible byte values | Longer sequences for non-ASCII text |
| V3 → V4 | Learned positions are a fixed table, and decoding repeats work | RoPE and KV-cache, plus RMSNorm and SwiGLU | More intricate inference code |

---

## Architecture

### V1–V3: GPT-2 style Pre-LN decoder

The three versions differ only in the tokenizer and vocabulary size `V`.

```text
              Token IDs (B, T)
         ┌───────────┴───────────┐
         ▼                       ▼
 Token Embedding (V×128)  Position Embedding (128×128)
         └───────────┬───────────┘
                     ▼  (+) → Dropout
   ╔═════════════════════════════════════╗
   ║  DECODER BLOCK (× 4)                ║
   ║  x ─────────────────────┐           ║
   ║  LayerNorm              │           ║
   ║  Causal Self-Attention  │ 4 × 32    ║
   ║  (+) ◄──────────────────┘           ║
   ║   ├─────────────────────┐           ║
   ║  LayerNorm              │           ║
   ║  FFN 128→512 (GELU)→128 │           ║
   ║  (+) ◄──────────────────┘           ║
   ╚═════════════════════════════════════╝
                     ▼
     Final LayerNorm → LM Head (128→V)
                     ▼
            Logits (B, T, V)
```

### V4: modern Llama-style decoder

```text
              Token IDs (B, T)
                     ▼
        Token Embedding (V×128) ◄────────────┐
                     ▼  Dropout              │
   ╔═════════════════════════════════════╗   │
   ║  DECODER BLOCK (× 4)                ║   │
   ║  x ─────────────────────┐           ║   │
   ║  RMSNorm                │           ║   │ weight
   ║  Fused QKV (128→384)    │           ║   │ tying
   ║  RoPE on Q, K           │ KV-cache  ║   │
   ║  Causal Attention       │           ║   │
   ║  (+) ◄──────────────────┘           ║   │
   ║   ├─────────────────────┐           ║   │
   ║  RMSNorm                │           ║   │
   ║  SwiGLU 128→352→128     │           ║   │
   ║  (+) ◄──────────────────┘           ║   │
   ╚═════════════════════════════════════╝   │
                     ▼                       │
       Final RMSNorm → LM Head (128→V) ──────┘
                     ▼
            Logits (B, T, V)
```

### V4 inference: prefill, then cached decode

```text
PREFILL   Prompt [t0 … tp-1] ──► model ──► KV-cache (B, 4, Tp, 32) ──► sample tp

DECODE    [tp] ──► rotate at position Tp ──► append K, V to cache
               ──► attend over Tp+1 keys ──► sample tp+1 ──► repeat
```

With a cache, each new token costs O(T) attention work instead of O(T²). Once the sequence reaches the 128-token context window, the app rebuilds the cache over a sliding window at every step, so the speed-up applies only up to that length.

---

## Following a Tensor Through V1–V3

With batch `B`, sequence length `T ≤ 128`, width `C = 128` and vocabulary `V`:

| Stage | Output shape |
| --- | --- |
| Token IDs | `(B, T)` |
| Token + position embeddings | `(B, T, 128)` |
| Q, K, V per head | `(B, T, 32)` |
| Attention weights per head | `(B, T, T)` |
| 4 heads concatenated and projected | `(B, T, 128)` |
| FFN hidden layer | `(B, T, 512)` |
| Block output | `(B, T, 128)` |
| Logits | `(B, T, V)` |

---

## Core Math

**Causal self-attention**, with $d_h = C / n_{\text{heads}} = 32$ and a mask that sets future positions ($j > i$) to $-\infty$:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_h}} + M\right)V$$

**Pre-norm residual block:**

$$x_1 = x + \text{Attn}(\text{Norm}_1(x)), \qquad x_2 = x_1 + \text{FFN}(\text{Norm}_2(x_1))$$

**RMSNorm (V4):**

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2 + \epsilon}} \odot g$$

**SwiGLU (V4):**

$$\text{SwiGLU}(x) = W_{\text{down}}\left(\text{SiLU}(W_{\text{gate}}x) \odot W_{\text{val}}x\right)$$

**RoPE (V4):** each pair of dimensions in $Q$ and $K$ is rotated by the angle $m\theta_i$, where $m$ is the token position. Attention scores then depend on relative position.

**Training objective:** next-token cross-entropy,

$$\mathcal{L} = -\frac{1}{BT}\sum_{b,t} \log p_\theta(x_{b,t+1} \mid x_{b,\le t})$$

**Decoding controls**

| Control | Effect |
| --- | --- |
| Temperature | Divides logits; below 1 sharpens the distribution, above 1 flattens it |
| Top-K | Keeps only the `K` most likely tokens |
| Top-P | Keeps the smallest set of tokens whose probability reaches `P` |

---

## Project Structure

```text
ScratchGPT/
├── tokenizer/
│   ├── char_tokenizer.py     # Character vocabulary
│   ├── bpe_tokenizer.py      # Byte-Pair Encoding
│   ├── bpe_512.json          # Saved BPE vocabulary and merges
│   └── byte_tokenizer.py     # UTF-8 bytes
├── data/                     # Tiny Shakespeare and dataset sampler
├── embeddings/               # Token and positional embeddings
├── attention/
│   ├── self_attention.py     # Causal attention (V1–V3)
│   ├── rope.py               # Rotary position embeddings (V4)
│   └── rope_attention.py     # Fused RoPE attention
├── transformer/
│   ├── block.py              # Pre-LN decoder block (V1–V3)
│   ├── modern_block.py       # RMSNorm + SwiGLU decoder block (V4)
│   └── modern_layers.py      # RMSNorm and SwiGLU layers (V4)
├── model/
│   ├── gpt.py                # V1–V3 model
│   └── gpt_v4.py             # V4 model
├── training/trainer.py       # AdamW, warmup + cosine decay, clipping
├── generation/sampler.py     # Sampling
├── experiments/
│   ├── eval_suite.py         # Sampling quality evaluation
│   ├── ablation_heads.py     # Single-head vs. multi-head experiment
│   ├── ablation_residuals.py # Residual connection experiment
│   ├── ablation_scaling.py   # Context and depth scaling experiment
│   └── ablation_sampling.py  # Sampling strategy experiment
├── checkpoints/              # Saved models
├── main.py                   # Train V1
├── train_v2.py               # Train V2
├── train_v3.py               # Train V3
├── train_v4.py               # Train V4
├── app.py                    # Streamlit app
├── generate.py               # V1 sampling comparison
├── .streamlit/               # Streamlit configuration
└── requirements.txt
```

---

## Model Configuration

Tuned for CPU-only training on a Ryzen 5 7430U with 8 GB RAM. All versions use `block_size=128`, `n_embd=128`, `n_head=4` and `n_layer=4`; V1–V3 use `dropout=0.1`.

| Version | Parameters | Random-guess loss | Validation loss |
| --- | --- | --- | --- |
| V1 | ~817K | 4.1744 | ~1.55–1.65 |
| V2 | ~931K | 6.2383 | add your result |
| V3 | ~866K | 5.5452 | 1.7678 (step 2,250), 2.5505 bits/byte |
| V4 | add your count | ln(V) | add your result |

Losses are per token, so they aren't directly comparable across tokenizers. Compare **bits per character** instead: `loss / ln(2) / average characters per token`.

---

### Bits per character

| Version | Bits per character |
| --- | --- |
| V1 | ~2.24–2.38 |
| V2 | add your result |
| V3 | ~2.55 (ASCII text, so 1 byte = 1 character) |
| V4 | add your result |

Lower is better. On these figures V1 is ahead of V3: a wider vocabulary alone doesn't improve compression at this size and training budget.

### V2 training recipe

| Setting | Value |
| --- | --- |
| Optimizer | AdamW with gradient clipping |
| Steps / batch size | 2,500 / 32 |
| Learning rate | 100-step warmup to `5e-4`, cosine decay to `5e-5` |
| Evaluation | Every 250 steps |
| Seed | 42 |
| Data split | 90% train, 10% validation |

---

## Model Evaluation

Run the sampling quality evaluation suite:

```bash
python experiments/eval_suite.py
```

The suite evaluates the V4 checkpoint when available, otherwise it falls back to V1. Across multiple seeds, it compares greedy decoding with conservative, balanced, nucleus-only, creative and unfiltered sampling, reporting:

| Metric | Meaning |
| --- | --- |
| Mean entropy | Distribution uncertainty at each generated token |
| Distinct-1 / Distinct-2 | Unique unigram / bigram ratios |
| 3-gram repetition | Fraction of repeated trigram content |

It prints qualitative generation samples and saves a diversity-versus-repetition chart to `experiments/ablation_sampling.png`.

---

## Quickstart

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python main.py                  # Train V1
python train_v2.py              # Train V2 (also builds the BPE vocabulary)
python train_v3.py              # Train V3
python train_v4.py              # Train V4

streamlit run app.py            # Web app
python generate.py              # Compare sampling temperatures (V1)
```

### Inside the app

| Tab | What you can do |
| --- | --- |
| **Generate** | Prompt any version, tune sampling and see generation speed |
| **Tokens** | Compare how text splits into characters, subwords or bytes |
| **Attention** | Pick a layer and head and view its causal heatmap |
| **Training** | Plot train and validation loss against random guessing |

---

## Limitations

- Trained only on Tiny Shakespeare, so it imitates style and has no factual knowledge.
- The context window is 128 tokens.
- V1 and V2 can only encode characters that appear in the training text.
- This is a learning project, not a production model.

---

## Roadmap

* [x] **V1:** Character-level GPT
* [x] **V2:** BPE subword tokenizer
* [x] **V3:** Byte-level GPT
* [x] **V4:** RMSNorm, SwiGLU, RoPE and KV-cache

## Ablation & Visualization Experiments

* [x] Attention heatmaps for all versions
* [x] Single-head (`1×128`) vs. multi-head (`4×32`) attention
* [x] Residual connection removal and gradient norm decay
* [x] Context length (`64` / `128` / `256`) and depth (`2` / `4` / `6`) scaling
* [x] Sampling trade-offs: Temperature, Top-K and Top-P
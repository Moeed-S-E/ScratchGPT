# ScratchGPT — Decoder-Only Transformer Built From Scratch

A miniature GPT-style decoder-only Transformer implemented and trained from scratch in **PyTorch** to master the internal mathematics, tensor mechanics, and engineering trade-offs of modern Large Language Models without relying on high-level `transformers` abstractions.

It ships in three versions: **V1** (character-level), **V2** (from-scratch BPE subwords), and **V3** (UTF-8 byte-level), comparable side by side in a Streamlit app.

---

## Architecture Overview

ScratchGPT follows the **Pre-LN (Pre-Layer Normalization)** decoder-only Transformer design:

```text
Input Token IDs (B, T)
       │
       ├──► Token Embedding Table (V × C)
       └──► Positional Embedding Table (T_max × C)
                 │
                 ▼  (+) + Dropout
       ┌─────────────────────────┐
       │   Transformer Block × N │
       │  ┌───────────────────┐  │
       │  │ LayerNorm         │  │
       │  │ Causal Multi-Head │  │
       │  │ Self-Attention    │  │
       │  └─────────┬─────────┘  │
       │            ▼ (+) Residual
       │  ┌───────────────────┐  │
       │  │ LayerNorm         │  │
       │  │ Feed-Forward MLP  │  │
       │  │ (4× C, GELU)      │  │
       │  └─────────┬─────────┘  │
       │            ▼ (+) Residual
       └─────────────────────────┘
                 │
                 ▼
         Final LayerNorm
                 │
                 ▼
     Linear LM Head (C → V)
                 │
                 ▼
       Next-Token Logits (B, T, V)
```

### Core Mathematical Components

1. **Input Representation:**

$$X_0 = W_e[x] + W_p[p] \in \mathbb{R}^{B \times T \times C}$$

2. **Scaled Dot-Product Causal Self-Attention:**

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_h}} + M_{\text{causal}}\right)V$$

where $d_h = C / n_{\text{heads}}$. Scaling by $\sqrt{d_h}$ prevents dot-product variance explosion, and $M_{\text{causal}}$ sets upper-triangular entries ($j > i$) to $-\infty$ to prevent future-token leakage.

3. **Pre-LN Residual Decoder Block:**

$$x_1 = x + \text{MultiHeadAttention}(\text{LayerNorm}_1(x)), \qquad x_2 = x_1 + \text{FeedForward}(\text{LayerNorm}_2(x_1))$$

4. **Autoregressive Decoding:**
Applies **Temperature scaling** ($z_i / T$), **Top-K filtering**, and **Top-P (Nucleus) sampling** while cropping context to the trailing `block_size` tokens.

---

## Project Structure

```text
ScratchGPT/
├── tokenizer/
│   ├── char_tokenizer.py      # V1: character-level vocabulary (stoi / itos)
│   ├── bpe_tokenizer.py       # V2: Byte-Pair Encoding tokenizer
│   ├── bpe_512.json           # Saved V2 vocabulary and merge rules
│   └── byte_tokenizer.py      # V3: UTF-8 byte-level tokenizer (256 values)
├── data/
│   ├── input.txt              # Tiny Shakespeare corpus (1,115,394 chars, 65 unique)
│   └── dataset.py             # Contiguous 90/10 train/val split & shifted batch sampler
├── embeddings/
│   └── token_embedding.py     # Learned token + positional embeddings
├── attention/
│   └── self_attention.py      # Manual single-head & multi-head causal attention
├── transformer/
│   └── block.py               # Pre-LN decoder block, GELU FFN, residual stream
├── model/
│   └── gpt.py                 # Full ScratchGPT model, GPTConfig & weight init
├── training/
│   └── trainer.py             # AdamW, warmup + cosine decay, grad clipping, checkpointing
├── generation/
│   └── sampler.py             # Autoregressive generator (Temperature, Top-K, Top-P)
├── experiments/               # Loss curves, attention heatmaps & ablation studies
├── checkpoints/               # Saved model checkpoints (.pt)
├── main.py                    # End-to-end V1 training entry point
├── train_v2.py                # V2 BPE training entry point
├── train_v3.py                # V3 byte-level training entry point
├── app.py                     # Streamlit app: V1/V2/V3 switcher & visualizers
├── generate.py                # Inference & sampling strategy comparison script
└── requirements.txt           # Reproducible CPU-only dependencies
```

---

## Model Configurations (CPU-Optimized)

Tuned to train cleanly on lightweight consumer hardware (Ryzen 5 7430U, 8 GB RAM, CPU-only):

| Hyperparameter | V1 | V2 | V3 | Description |
| --- | --- | --- | --- | --- |
| `vocab_size` | `65` | `512` | `256` | Characters, BPE subwords, or UTF-8 bytes |
| `block_size` | `128` | `128` | `128` | Maximum context window length |
| `n_embd` | `128` | `128` | `128` | Embedding / hidden channel dimension ($C$) |
| `n_head` | `4` | `4` | `4` | Parallel causal attention heads ($d_h = 32$) |
| `n_layer` | `4` | `4` | `4` | Stacked Transformer decoder blocks |
| `dropout` | `0.1` | `0.1` | `0.1` | Regularization rate across attention & MLP |
| **Parameters** | **~817K** | **~931K** | **~866K** | About 3–4 MB of weights |

---

## Quickstart

### 1. Environment Setup (CPU-Only)

```bash
python -m venv venv
source venv/bin/activate        # Windows: .\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Train ScratchGPT V1

Trains on Tiny Shakespeare for 2,500 steps with warmup + cosine learning-rate scheduling, saves the best validation checkpoint to `checkpoints/gpt_v1.pt`, and exports the loss curve to `experiments/v1_loss_curve.png`:

```bash
python main.py
```

* **Untrained Theoretical Baseline Loss:** $-\ln(1/65) \approx 4.1744$
* **Trained V1 Validation Loss (2,500 steps):** `~1.55 – 1.65`

### 3. Train ScratchGPT V2

Learns a 512-token BPE vocabulary (cached in `tokenizer/bpe_512.json`), then trains for 2,500 steps (batch size 32, learning rate `5e-4` → `5e-5`, 100 warmup steps). Saves to `checkpoints/gpt_v2.pt` and `experiments/v2_loss_curve.png`:

```bash
python train_v2.py
```

* **Untrained Theoretical Baseline Loss:** $\ln(512) \approx 6.2383$
* **Trained V2 Validation Loss (2,500 steps):** `add your result`

> V1 and V2 losses are not directly comparable: V1 is measured per character, V2 per subword token. Divide the V2 loss by its average characters per token for a fairer comparison.

### 4. Train ScratchGPT V3

Encodes text as raw UTF-8 bytes, so the model has a fixed 256-value vocabulary and no out-of-vocabulary tokens. Trains for 2,500 steps and saves to `checkpoints/gpt_v3.pt` and `experiments/v3_loss_curve.png`:

```bash
python train_v3.py
```

* **Untrained Theoretical Baseline Loss:** $\ln(256) \approx 5.5452$
* **Trained V3 Validation Loss (2,250 steps):** `1.7678`
* **Bits Per Byte:** `2.5505`

The byte-level loss is directly comparable to V1 and V2 by characters/bytes converted to bits-per-byte where needed.

### 5. Launch the Web App

Switch between V1, V2, and V3; generate text; inspect characters, subword tokens, or UTF-8 bytes; and view attention heatmaps and training curves:

```bash
streamlit run app.py
```

### 6. Generate Shakespearean Text

Loads the trained V1 checkpoint and compares Conservative (`T=0.6`), Balanced (`T=0.8`), and Creative (`T=1.1`) sampling:

```bash
python generate.py
```

---

## Progressive Model Roadmap

* [x] **V1 — Character-Level GPT:** End-to-end decoder architecture trained on Tiny Shakespeare (`vocab_size=65`).
* [x] **V2 — Subword / BPE Tokenizer:** Replace character tokens with Byte-Pair Encoding to compress sequence length and capture morphemes.
* [x] **V3 — Byte-Level GPT:** UTF-8 byte vocabulary (`vocab_size=256`) for universal text representation without out-of-vocabulary tokens.
* [ ] **V4 — Architectural Upgrades:** RMSNorm, SwiGLU feed-forward layers, Rotary Position Embeddings (RoPE), and KV-cache inference.

---

## Ablation & Visualization Experiments

* [x] **Attention Weight Visualization:** Head-level causal attention heatmaps for both versions, in the web app.
* [ ] **Single-Head vs. Multi-Head Attention:** Compare validation loss at equal parameter counts (`1×128` vs. `4×32`).
* [ ] **Residual Connection Ablation:** Measure gradient norm decay and training instability when skip connections are removed.
* [ ] **Context Length & Depth Scaling:** Evaluate `block_size` (`64` vs. `128` vs. `256`) and `n_layer` (`2` vs. `4` vs. `6`).
* [ ] **Sampling Trade-Offs:** Systematic comparison of Temperature, Top-K, and Top-P on repetition and coherence.
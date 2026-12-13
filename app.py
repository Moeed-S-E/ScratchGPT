import html
import math
import os
import time

import pandas as pd
import plotly.express as px
import streamlit as st
import torch
import torch.nn.functional as F

from attention.rope import apply_rope
from generation.sampler import TextGenerator
from model.gpt_v4 import GPTV4Config, ScratchGPTV4
from tokenizer.bpe_tokenizer import BPETokenizer
from tokenizer.byte_tokenizer import ByteTokenizer
from tokenizer.char_tokenizer import CharTokenizer

st.set_page_config(page_title="ScratchGPT", page_icon="◐", layout="wide")

DATA_PATH = "data/input.txt"
BPE_PATH = "tokenizer/bpe_512.json"
MODELS = {
    "V1 Char": {"checkpoint": "checkpoints/gpt_v1.pt", "train": "python main.py"},
    "V2 BPE": {"checkpoint": "checkpoints/gpt_v2.pt", "train": "python train_v2.py"},
    "V3 Byte": {"checkpoint": "checkpoints/gpt_v3.pt", "train": "python train_v3.py"},
    "V4 RoPE": {"checkpoint": "checkpoints/gpt_v4.pt", "train": "python train_v4.py"},
}

INK, MUTED, LINE, PINE = "#161616", "#6B6B66", "#E4E4DE", "#0F5C46"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400&family=Schibsted+Grotesk:wght@400;500;700&display=swap');
    .stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp h1 {{
        font-family: 'Schibsted Grotesk', system-ui, sans-serif;
    }}
    .block-container {{ max-width: 1040px; padding-top: 3.5rem; }}
    #MainMenu, footer {{ visibility: hidden; }}
    header[data-testid="stHeader"] {{ background: transparent; }}
    section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
    .hero h1 {{ font-size: clamp(2.4rem, 6vw, 4rem); letter-spacing: -0.045em; line-height: 1; margin: 0; padding: 0; }}
    .hero p {{ color: {MUTED}; max-width: 34rem; margin: .8rem 0 2rem; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 2rem; border-bottom: 1px solid {LINE}; }}
    .stTabs [data-baseweb="tab"] {{ padding-left: 0; padding-right: 0; }}
    .stButton button, .stDownloadButton button {{ border-radius: 999px; padding: .5rem 1.5rem; }}
    .stTextArea textarea, .stTextInput input {{ background: #fff; }}
    .script {{
        font-family: 'Newsreader', Georgia, serif; font-size: 1.22rem; line-height: 1.75;
        white-space: pre-wrap; overflow-wrap: anywhere; background: #fff; color: {INK};
        border: 1px solid {LINE}; border-radius: 6px; padding: 2.5rem clamp(1.25rem, 6vw, 4rem); margin: 1rem 0;
    }}
    .script span {{ color: {MUTED}; }}
    .perf {{ color: {MUTED}; font-size: .84rem; margin-bottom: .75rem; }}
    .tokens {{ background: #fff; border: 1px solid {LINE}; border-radius: 6px; padding: 1.5rem; line-height: 2.4; }}
    .tokens i {{ font-style: normal; font-family: ui-monospace, monospace; white-space: pre; padding: .25rem .2rem; margin-right: 2px; border-radius: 4px; background: #E3EEE7; }}
    .tokens i:nth-of-type(even) {{ background: #ECECE6; }}
    .specs {{ display: grid; grid-template-columns: 1fr auto; gap: .55rem 1rem; font-size: .88rem; }}
    .specs span {{ color: {MUTED}; }}
    .specs b {{ font-weight: 500; text-align: right; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_text() -> str:
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return f.read()


@st.cache_resource
def load_char_tokenizer() -> CharTokenizer:
    return CharTokenizer(load_text())


@st.cache_resource
def load_bpe() -> BPETokenizer:
    return BPETokenizer.load(BPE_PATH)


@st.cache_data
def chars_per_token() -> float:
    """Measured on a slice of the validation split."""
    text = load_text()
    sample = text[int(len(text) * 0.9):][:10_000]
    return len(sample) / len(load_bpe().encode(sample))


@st.cache_resource
def load_generator(checkpoint_path: str) -> tuple[TextGenerator, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    generator = TextGenerator.from_checkpoint(checkpoint_path, device="cpu")
    return generator, ckpt


@st.cache_resource
def load_v4_model(checkpoint_path: str) -> tuple[ScratchGPTV4, dict]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = ScratchGPTV4(GPTV4Config(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def generate_v4_cached(model, idx, max_new_tokens=250, temperature=0.8, top_k=40, top_p=0.90):
    """Autoregressive generation for V4 with KV-cache, temperature, Top-K and Top-P."""
    block_size = model.config.block_size
    logits, _, past_kvs = model(idx[:, -block_size:], use_cache=True)

    for step in range(max_new_tokens):
        step_logits = logits[:, -1, :] / temperature

        if top_k:
            v, _ = torch.topk(step_logits, min(top_k, step_logits.size(-1)))
            step_logits[step_logits < v[:, [-1]]] = float("-inf")

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(step_logits, descending=True)
            remove = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1) > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            step_logits[remove.scatter(1, sorted_indices, remove)] = float("-inf")

        idx_next = torch.multinomial(F.softmax(step_logits, dim=-1), num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)

        if step == max_new_tokens - 1:
            break  # no need for another forward pass
        if past_kvs[0][0].size(2) >= block_size:
            # Cache is full: rebuild it over the sliding window
            logits, _, past_kvs = model(idx[:, -block_size:], use_cache=True)
        else:
            logits, _, past_kvs = model(idx_next, past_kvs=past_kvs, use_cache=True)

    return idx


@torch.no_grad()
def evaluate_model_on_validation(model, tokenizer, is_v4, max_windows=64):
    """Evaluate mean next-token cross-entropy on the validation split."""
    text = load_text()
    split = int(len(text) * 0.9)
    ids = tokenizer.encode(text[split:])
    block_size = model.config.block_size
    if len(ids) < block_size + 1:
        return None

    losses = []
    step = max(1, (len(ids) - block_size - 1) // max_windows)
    for start in range(0, len(ids) - block_size - 1, step):
        chunk = torch.tensor([ids[start:start + block_size + 1]], dtype=torch.long)
        inputs, targets = chunk[:, :-1], chunk[:, 1:]
        if is_v4:
            logits, _ = model(inputs)
        else:
            logits, _ = model(inputs)
        losses.append(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item())
        if len(losses) >= max_windows:
            break
    return sum(losses) / len(losses)


@torch.no_grad()
def generate_with_metrics(model_runner, tokenizer, prompt_ids, max_new_tokens, temperature, top_k, top_p, is_v4):
    """Generate text and report mean filtered entropy and generated text metrics."""
    idx = prompt_ids.clone()
    block_size = model_runner.config.block_size if is_v4 else model_runner.model.config.block_size
    entropies = []
    past_kvs = None

    if is_v4:
        logits, _, past_kvs = model_runner(idx[:, -block_size:], use_cache=True)

    for step in range(max_new_tokens):
        if is_v4:
            step_logits = logits[:, -1, :].clone()
        else:
            step_logits, _ = model_runner.model(idx[:, -block_size:])
            step_logits = step_logits[:, -1, :].clone()

        if temperature == 0.0:
            idx_next = torch.argmax(step_logits, dim=-1, keepdim=True)
            entropies.append(0.0)
        else:
            scaled = step_logits / temperature
            if top_k is not None and top_k > 0:
                values, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                scaled[scaled < values[:, [-1]]] = float("-inf")
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cumulative_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = False
                scaled[remove.scatter(1, sorted_indices, remove)] = float("-inf")

            probs = F.softmax(scaled, dim=-1)
            valid_probs = probs[probs > 0]
            entropies.append(-(valid_probs * valid_probs.log()).sum().item())
            idx_next = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, idx_next), dim=1)
        if is_v4 and step < max_new_tokens - 1:
            if past_kvs[0][0].size(2) >= block_size: # type: ignore
                logits, _, past_kvs = model_runner(idx[:, -block_size:], use_cache=True)
            else:
                logits, _, past_kvs = model_runner(idx_next, past_kvs=past_kvs, use_cache=True)

    generated_ids = idx[0, prompt_ids.size(1):].tolist()
    words = tokenizer.decode(generated_ids).split()
    if len(words) < 3:
        metrics = {"distinct_1": 0.0, "distinct_2": 0.0, "rep_3gram": 0.0}
    else:
        bigrams = list(zip(words, words[1:]))
        trigrams = list(zip(words, words[1:], words[2:]))
        metrics = {
            "distinct_1": len(set(words)) / len(words),
            "distinct_2": len(set(bigrams)) / len(bigrams),
            "rep_3gram": 1.0 - len(set(trigrams)) / len(trigrams),
        }
    return tokenizer.decode(generated_ids), sum(entropies) / len(entropies), metrics


@torch.no_grad()
def extract_attention_weights(model_or_gen, idx, layer_idx, head_idx, is_v4):
    """Return the (T, T) attention matrix of one head without changing model files."""
    model = model_or_gen if is_v4 else model_or_gen.model
    idx = idx[:, -model.config.block_size:]

    if not is_v4:
        x = model.embeddings(idx)
        for i in range(layer_idx):
            x = model.blocks[i](x)
        block = model.blocks[layer_idx]
        _, weights = block.attn.heads[head_idx](block.ln1(x), return_weights=True)
        return weights[0]

    B, T = idx.shape
    x = model.tok_emb(idx)
    for i in range(layer_idx):
        x, _ = model.blocks[i](x, use_cache=False)

    block = model.blocks[layer_idx]
    attn = block.attn
    q, k, _ = attn.qkv_proj(block.norm1(x)).chunk(3, dim=-1)
    q = q.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)
    k = k.view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)
    q = apply_rope(q, attn.rope_cos, attn.rope_sin, pos_offset=0)
    k = apply_rope(k, attn.rope_cos, attn.rope_sin, pos_offset=0)

    scores = (q[:, head_idx] @ k[:, head_idx].transpose(-2, -1)) * attn.head_dim ** -0.5
    scores = scores.masked_fill(attn.tril[:T, :T] == 0, float("-inf"))
    return F.softmax(scores, dim=-1)[0]


def style_figure(fig, height):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Schibsted Grotesk, sans-serif", color=INK),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def show_chips(labels, ids):
    chips = "".join(
        f'<i title="ID {i}">{html.escape(label)}</i> ' for label, i in zip(labels, ids)
    )
    st.markdown(f'<div class="tokens">{chips}</div>', unsafe_allow_html=True)
    with st.expander("Token IDs"):
        st.code(str(ids), language="text")


def visible(piece: str) -> str:
    return piece.replace(" ", "·").replace("\n", "↵")


st.markdown(
    '<div class="hero"><h1>ScratchGPT</h1>'
    "<p>A small decoder-only Transformer, built from scratch in PyTorch "
    "and trained on Shakespeare.</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    version = st.radio("Model", list(MODELS), horizontal=True)

is_v4 = version == "V4 RoPE"
checkpoint = MODELS[version]["checkpoint"]

if not os.path.exists(checkpoint):
    st.error(f"Missing `{checkpoint}`. Run `{MODELS[version]['train']}` to create it.")
    st.stop()

if is_v4:
    runner, ckpt = load_v4_model(checkpoint)
    model = runner
else:
    runner, ckpt = load_generator(checkpoint)
    model = runner.model
cfg = model.config
total_params = sum(p.numel() for p in model.parameters())

# The vocabulary size tells us which tokenizer the checkpoint was trained with
is_byte = cfg.vocab_size == 256
is_bpe = cfg.vocab_size == 512

if is_bpe and not os.path.exists(BPE_PATH):
    st.error(f"Missing `{BPE_PATH}`. Run `python train_v2.py` to create the BPE tokenizer.")
    st.stop()

if is_bpe:
    tokenizer, unit = load_bpe(), "tokens"
    alphabet = tokenizer.char_to_id
elif is_byte:
    tokenizer, unit = ByteTokenizer(), "bytes"
    alphabet = None
else:
    tokenizer, unit = load_char_tokenizer(), "characters"
    alphabet = tokenizer.stoi


def keep_supported(text: str) -> str:
    return text if alphabet is None else "".join(c for c in text if c in alphabet)


with st.sidebar:
    st.subheader("Sampling")
    max_new_tokens = st.slider(f"Length ({unit})", 50, 600, 250, 25)
    temperature = st.slider("Temperature", 0.2, 1.5, 0.8, 0.05, help="Lower is safer, higher is more varied.")
    top_k = st.slider("Top-K", 1, cfg.vocab_size, 40, key=f"topk_{version}") if st.toggle("Use Top-K", value=True) else None
    top_p = st.slider("Top-P", 0.50, 0.99, 0.90, 0.01) if st.toggle("Use Top-P", value=True) else None

    st.divider()
    st.subheader("Details")
    # Loss is in nats per token; convert so all four versions are comparable
    bits_per_char = ckpt["val_loss"] / math.log(2) / (chars_per_token() if is_bpe else 1)
    specs = {
        "Architecture": "RMSNorm · RoPE · SwiGLU · KV-Cache" if is_v4 else "LayerNorm · Learned Pos · GELU",
        "Parameters": f"{total_params:,}",
        "Layers": cfg.n_layer,
        "Heads": cfg.n_head,
        "Embedding size": cfg.n_embd,
        "Context": f"{cfg.block_size} {unit}",
        "Vocabulary": f"{cfg.vocab_size} {unit}",
        "Best val loss": f"{ckpt['val_loss']:.4f}",
        "Bits per character": f"{bits_per_char:.4f}",
        "At step": ckpt["step"],
    }
    rows = "".join(f"<span>{k}</span><b>{v}</b>" for k, v in specs.items())
    st.markdown(f'<div class="specs">{rows}</div>', unsafe_allow_html=True)

tab_gen, tab_tok, tab_attn, tab_metrics, tab_eval, tab_sampling = st.tabs(
    ["Generate", "Tokens", "Attention", "Training", "Evaluation", "Sampling"]
)

with tab_gen:
    presets = {
        "First Citizen": "FIRST CITIZEN:\nBefore we proceed any further, ",
        "King Richard": "KING RICHARD:\nWhat say you now, ",
        "Monologue": "To be, or not to be, ",
        "Custom": "MENENIUS:\n",
    }
    preset = st.radio("Starter", list(presets), horizontal=True)
    prompt_text = st.text_area("Prompt", value=presets[preset], height=110)

    valid_prompt = keep_supported(prompt_text)
    if valid_prompt != prompt_text:
        st.warning("Characters outside the model's vocabulary will be removed.")

    if st.button("Generate text", type="primary"):
        if not valid_prompt:
            st.warning("Type at least one supported character.")
        else:
            with st.spinner("Writing…"):
                idx = torch.tensor([tokenizer.encode(valid_prompt)], dtype=torch.long)
                options = dict(max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p)
                t0 = time.perf_counter()
                if is_v4:
                    out = generate_v4_cached(runner, idx, **options) # type: ignore
                else:
                    out = runner.generate(idx, **options) # type: ignore
                elapsed = time.perf_counter() - t0
                # Store the length with the output so moving the slider doesn't relabel it
                st.session_state[f"output_{version}"] = (
                    valid_prompt, tokenizer.decode(out[0].tolist()), elapsed, max_new_tokens
                )

    if f"output_{version}" in st.session_state:
        used_prompt, text, elapsed, count = st.session_state[f"output_{version}"]
        head = used_prompt if text.startswith(used_prompt) else ""
        body = f"<span>{html.escape(head)}</span>{html.escape(text[len(head):])}".replace("\n", "<br>")
        st.markdown(f'<div class="script">{body}</div>', unsafe_allow_html=True)
        cache_tag = " · KV-Cache active" if is_v4 else ""
        st.markdown(
            f'<div class="perf">Generated {count} {unit} in {elapsed:.2f}s ({count / elapsed:.1f} {unit}/s{cache_tag})</div>',
            unsafe_allow_html=True,
        )
        st.download_button("Download text", text, file_name=f"scratchgpt_{version[:2].lower()}.txt")

with tab_tok:
    st.caption(f"See how {version} splits text into {unit}. Hover one to see its ID.")
    default = "FIRST CITIZEN:\nCafé, hear me speak ☕" if is_byte else "FIRST CITIZEN:\nBefore we proceed any further."
    raw = st.text_area("Text to tokenize", value=default, key=f"tok_{version}")
    clean = keep_supported(raw)
    if clean != raw:
        st.warning("Characters outside the model's vocabulary were removed.")
    if clean:
        ids = tokenizer.encode(clean)
        m1, m2, m3 = st.columns(3)
        m1.metric("Characters", len(clean))
        m2.metric(unit.capitalize(), len(ids))
        m3.metric(f"Characters per {unit[:-1]}", f"{len(clean) / len(ids):.2f}")
        if is_byte:
            labels = [visible(chr(i)) if 32 <= i <= 126 or i == 10 else f"0x{i:02X}" for i in ids]
        else:
            labels = [visible(tokenizer.decode([i])) for i in ids]
        show_chips(labels, ids)

with tab_attn:
    st.caption("See which earlier tokens each token looks at. Future positions are always zero.")
    col1, col2, col3 = st.columns([2, 1, 1])
    sample = col1.text_input("Text to inspect", value="FIRST CITIZEN:\nSpeak, speak.", max_chars=cfg.block_size)
    layer_idx = col2.selectbox("Layer", range(cfg.n_layer))
    head_idx = col3.selectbox("Head", range(cfg.n_head))

    seq = keep_supported(sample)
    token_ids = tokenizer.encode(seq)[-cfg.block_size:] if seq else []
    if len(token_ids) >= 2:
        ids = torch.tensor([token_ids], dtype=torch.long)
        weights = extract_attention_weights(runner, ids, layer_idx, head_idx, is_v4).numpy()
        if is_byte:
            labels = [f"{i}: 0x{t:02X}" for i, t in enumerate(token_ids)]
        else:
            labels = [f"{i}: {repr(tokenizer.decode([t]))[1:-1]}" for i, t in enumerate(token_ids)]
        fig = px.imshow(
            weights, x=labels, y=labels,
            color_continuous_scale=["#FFFFFF", "#9DC3AE", PINE, "#08261D"],
            labels={"x": "Attends to", "y": "Current token", "color": "Weight"},
        )
        style_figure(fig, 620)
    else:
        st.info("Enter enough text to make at least 2 tokens.")

with tab_metrics:
    history = ckpt.get("history")
    curve = f"experiments/{version[:2].lower()}_loss_curve.png"
    if history and history.get("step"):
        df = pd.DataFrame(
            {"Step": history["step"], "Train": history["train_loss"], "Validation": history["val_loss"]}
        )
        fig = px.line(df, x="Step", y=["Train", "Validation"], color_discrete_sequence=["#A3A39C", PINE])
        fig.add_hline(
            y=math.log(cfg.vocab_size), line_dash="dot", line_color=MUTED, annotation_text="Random guessing"
        )
        fig.update_layout(legend=dict(title="", orientation="h", y=1.08), yaxis_title="Loss")
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(gridcolor=LINE)
        style_figure(fig, 440)
    elif os.path.exists(curve):
        st.image(curve)
    else:
        st.info(f"This checkpoint has no training history. Run `{MODELS[version]['train']}` to record one.")

with tab_eval:
    st.caption(f"Evaluate {version} on the held-out final 10% of Tiny Shakespeare.")

    if st.button("Evaluate validation split", type="primary", key=f"eval_{version}"):
        with st.spinner("Measuring validation loss…"):
            live_loss = evaluate_model_on_validation(model, tokenizer, is_v4)
            st.session_state[f"live_eval_{version}"] = live_loss

    live_loss = st.session_state.get(f"live_eval_{version}")
    random_loss = math.log(cfg.vocab_size)
    measured_loss = live_loss if live_loss is not None else ckpt["val_loss"]
    measured_bits = measured_loss / math.log(2) / (chars_per_token() if is_bpe else 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validation loss", f"{measured_loss:.4f}", help="Nats per token")
    c2.metric("Perplexity", f"{math.exp(measured_loss):.2f}")
    c3.metric("Random guessing", f"{random_loss:.4f}")
    c4.metric("Bits per character", f"{measured_bits:.4f}")

    df = pd.DataFrame(
        {
            "Metric": ["Measured", "Random guessing"],
            "Loss": [measured_loss, random_loss],
        }
    )
    fig = px.bar(
        df,
        x="Metric",
        y="Loss",
        color="Metric",
        color_discrete_map={"Measured": PINE, "Random guessing": "#A3A39C"},
        text_auto=".3f", # type: ignore
    )
    fig.update_layout(showlegend=False, yaxis_title="Cross-entropy (nats)", xaxis_title="")
    fig.update_yaxes(gridcolor=LINE)
    style_figure(fig, 360)

    st.divider()
    st.caption("Saved ablation and scaling charts")
    chart_files = [
        "experiments/ablation_heads.png",
        "experiments/ablation_residuals.png",
        "experiments/ablation_scaling.png",
        "experiments/ablation_sampling.png",
    ]
    existing_charts = [path for path in chart_files if os.path.exists(path)]
    if existing_charts:
        chart_cols = st.columns(2)
        for index, path in enumerate(existing_charts):
            chart_cols[index % 2].image(path, caption=os.path.basename(path))
    else:
        st.info("No saved experiment charts are available yet.")

with tab_sampling:
    st.caption(f"Compare decoding strategies on {version} across several seeds.")

    prompt_text = st.text_input(
        "Sampling prompt",
        value="FIRST CITIZEN:\nBefore we proceed any further, ",
        key=f"sampling_prompt_{version}",
    )
    seed_count = st.slider("Seeds", 1, 5, 3, key=f"sampling_seeds_{version}")
    generation_length = st.slider(
        "Tokens per sample",
        50,
        250,
        150,
        25,
        key=f"sampling_length_{version}",
    )

    strategies = [
        {"name": "Greedy", "temperature": 0.0, "top_k": None, "top_p": None},
        {"name": "Conservative", "temperature": 0.5, "top_k": 20, "top_p": None},
        {"name": "Balanced", "temperature": 0.8, "top_k": 40, "top_p": 0.90},
        {"name": "Nucleus-only", "temperature": 0.9, "top_k": None, "top_p": 0.92},
        {"name": "Creative", "temperature": 1.1, "top_k": None, "top_p": 0.95},
    ]

    if st.button("Run sampling comparison", type="primary", key=f"run_sampling_{version}"):
        clean_prompt = keep_supported(prompt_text)
        if not clean_prompt:
            st.warning("Type at least one supported character.")
        else:
            prompt_ids = torch.tensor([tokenizer.encode(clean_prompt)], dtype=torch.long)
            rows = []
            previews = {}
            progress = st.progress(0)
            total_runs = len(strategies) * seed_count
            run_number = 0

            for strategy in strategies:
                d1_values, d2_values, repetition_values, entropy_values = [], [], [], []
                for seed in range(seed_count):
                    torch.manual_seed(100 + seed)
                    text, entropy, metrics = generate_with_metrics(
                        runner,
                        tokenizer,
                        prompt_ids,
                        generation_length,
                        strategy["temperature"],
                        strategy["top_k"],
                        strategy["top_p"],
                        is_v4,
                    )
                    d1_values.append(metrics["distinct_1"])
                    d2_values.append(metrics["distinct_2"])
                    repetition_values.append(metrics["rep_3gram"])
                    entropy_values.append(entropy)
                    if seed == 0:
                        previews[strategy["name"]] = text[:180].replace("\n", " ")
                    run_number += 1
                    progress.progress(run_number / total_runs)

                rows.append(
                    {
                        "Strategy": strategy["name"],
                        "Entropy": sum(entropy_values) / seed_count,
                        "Distinct-1": sum(d1_values) / seed_count,
                        "Distinct-2": sum(d2_values) / seed_count,
                        "3-Gram repetition": sum(repetition_values) / seed_count,
                    }
                )

            st.session_state[f"sampling_rows_{version}"] = rows
            st.session_state[f"sampling_previews_{version}"] = previews
            progress.empty()

    rows = st.session_state.get(f"sampling_rows_{version}")
    previews = st.session_state.get(f"sampling_previews_{version}", {})
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(
            df.style.format(
                {
                    "Entropy": "{:.3f}",
                    "Distinct-1": "{:.3f}",
                    "Distinct-2": "{:.3f}",
                    "3-Gram repetition": "{:.1%}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        fig = px.bar(
            df,
            x="Strategy",
            y=["Distinct-2", "Entropy"],
            barmode="group",
            color_discrete_sequence=[PINE, "#A3A39C"],
        )
        fig.update_layout(yaxis_title="Score", legend=dict(title="", orientation="h", y=1.08))
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(gridcolor=LINE)
        style_figure(fig, 420)

        for name, preview in previews.items():
            st.markdown(f"**{name}**")
            st.markdown(f'<div class="script">{html.escape(preview)}</div>', unsafe_allow_html=True)
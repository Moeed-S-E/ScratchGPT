import html
import math
import os

import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from generation.sampler import TextGenerator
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


@st.cache_resource
def load_byte_tokenizer() -> ByteTokenizer:
    return ByteTokenizer()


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


def extract_attention_weights(generator, idx, layer_idx, head_idx):
    """Return the (T, T) attention matrix of one head without changing model files."""
    model = generator.model
    idx_cond = idx[:, -model.config.block_size:]
    with torch.no_grad():
        x = model.embeddings(idx_cond)
        for i in range(layer_idx):
            x = model.blocks[i](x)
        block = model.blocks[layer_idx]
        _, weights = block.attn.heads[head_idx](block.ln1(x), return_weights=True)
    return weights[0]


def style_figure(fig, height):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Schibsted Grotesk, sans-serif", color=INK),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


st.markdown(
    '<div class="hero"><h1>ScratchGPT</h1>'
    "<p>A small decoder-only Transformer, built from scratch in PyTorch "
    "and trained on Shakespeare.</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    version = st.radio("Model", list(MODELS), horizontal=True)

is_bpe = version == "V2 BPE"
is_byte = version == "V3 Byte"
checkpoint = MODELS[version]["checkpoint"]
missing = [p for p in [checkpoint] + ([BPE_PATH] if is_bpe else []) if not os.path.exists(p)]
if missing:
    st.error(f"Missing `{'`, `'.join(missing)}`. Run `{MODELS[version]['train']}` to create it.")
    st.stop()

if is_bpe:
    tokenizer = load_bpe()
    alphabet = tokenizer.char_to_id  # type: ignore
    unit = "tokens"
elif is_byte:
    tokenizer = load_byte_tokenizer()
    alphabet = None
    unit = "bytes"
else:
    tokenizer = load_char_tokenizer()
    alphabet = tokenizer.stoi  # type: ignore
    unit = "characters"
generator, ckpt = load_generator(checkpoint)
cfg = generator.model.config
total_params = sum(p.numel() for p in generator.model.parameters())

with st.sidebar:
    st.subheader("Sampling")
    max_new_tokens = st.slider(f"Length ({unit})", 50, 600, 250, 25)
    temperature = st.slider("Temperature", 0.2, 1.5, 0.8, 0.05, help="Lower is safer, higher is more varied.")
    top_k = st.slider("Top-K", 1, cfg.vocab_size, 40, key=f"topk_{version}") if st.toggle("Use Top-K", value=True) else None
    top_p = st.slider("Top-P", 0.50, 0.99, 0.90, 0.01) if st.toggle("Use Top-P", value=True) else None

    st.divider()
    st.subheader("Details")
    specs = {
        "Parameters": f"{total_params:,}",
        "Layers": cfg.n_layer,
        "Heads": cfg.n_head,
        "Embedding size": cfg.n_embd,
        "Context": f"{cfg.block_size} {unit}",
        "Vocabulary": f"{cfg.vocab_size} {unit}",
        "Best val loss": f"{ckpt['val_loss']:.4f}",
        "Bits per byte": f"{ckpt['val_loss'] / math.log(2):.4f}" if is_byte else
                         f"{ckpt['val_loss'] / (chars_per_token() if is_bpe else 1):.4f}",
        "At step": ckpt["step"],
    }
    rows = "".join(f"<span>{k}</span><b>{v}</b>" for k, v in specs.items())
    st.markdown(f'<div class="specs">{rows}</div>', unsafe_allow_html=True)

tab_gen, tab_tok, tab_attn, tab_metrics = st.tabs(["Generate", "Tokens", "Attention", "Training"])

with tab_gen:
    presets = {
        "First Citizen": "FIRST CITIZEN:\nBefore we proceed any further, ",
        "King Richard": "KING RICHARD:\nWhat say you now, ",
        "Monologue": "To be, or not to be, ",
        "Custom": "MENENIUS:\n",
    }
    preset = st.radio("Starter", list(presets), horizontal=True)
    prompt_text = st.text_area("Prompt", value=presets[preset], height=110)

    if is_byte:
        valid_prompt = prompt_text
    else:
        valid_prompt = "".join(c for c in prompt_text if c in alphabet)
        if len(valid_prompt) != len(prompt_text):
            st.warning("Characters outside the model's vocabulary will be removed.")

    if st.button("Generate text", type="primary"):
        if not valid_prompt:
            st.warning("Type at least one supported character.")
        else:
            with st.spinner("Writing…"):
                idx = torch.tensor([tokenizer.encode(valid_prompt)], dtype=torch.long)
                out = generator.generate(
                    idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, top_p=top_p
                )
                st.session_state[f"output_{version}"] = (valid_prompt, tokenizer.decode(out[0].tolist()))

    if f"output_{version}" in st.session_state:
        used_prompt, text = st.session_state[f"output_{version}"]
        head = used_prompt if text.startswith(used_prompt) else ""
        st.markdown(
            # Newlines become entities so blank lines don't break Markdown's HTML block
            '<div class="script">'
            + f"<span>{html.escape(head)}</span>{html.escape(text[len(head):])}".replace("\n", "&#10;")
            + "</div>",
            unsafe_allow_html=True,
        )
        st.download_button("Download text", text, file_name=f"gpt_{version[:2].lower()}.txt")

with tab_tok:
    if is_byte:
        st.caption("See the UTF-8 bytes used by V3. Hover a byte to see its decimal ID.")
        raw = st.text_area("Text to tokenize", value="FIRST CITIZEN:\nCafé — hear me speak ☕")
        ids = tokenizer.encode(raw)
        m1, m2, m3 = st.columns(3)
        m1.metric("Characters", len(raw))
        m2.metric("UTF-8 bytes", len(ids))
        m3.metric("Bytes per character", f"{len(ids) / len(raw):.2f}" if raw else "0")
        chips = "".join(
            f'<i title="Byte {i}">{html.escape(chr(i) if 32 <= i <= 126 else "↵" if i == 10 else f"0x{i:02X}")}</i> '
            for i in ids
        )
        st.markdown(f'<div class="tokens">{chips}</div>', unsafe_allow_html=True)
        with st.expander("Byte IDs"):
            st.code(str(ids), language="text")
    elif is_bpe:
        st.caption("See how BPE groups characters into subwords. Hover a token to see its ID.")
        if not os.path.exists(BPE_PATH):
            st.info("Run `python train_v2.py` to create the BPE tokenizer.")
        bpe = load_bpe()
        raw = st.text_area("Text to tokenize", value="FIRST CITIZEN:\nBefore we proceed any further, hear me speak.")
        clean = "".join(c for c in raw if c in bpe.char_to_id)
        if clean != raw:
            st.warning("Characters outside the model's vocabulary were removed.")
        if clean:
            ids = bpe.encode(clean)
            m1, m2, m3 = st.columns(3)
            m1.metric("V1 characters", len(clean))
            m2.metric("V2 tokens", len(ids))
            m3.metric("Characters per token", f"{len(clean) / len(ids):.2f}")
            chips = "".join(
                f'<i title="ID {i}">'
                + html.escape(bpe.vocab[i]).replace(" ", "·").replace("\n", "↵")
                + "</i> "
                for i in ids
            )
            st.markdown(f'<div class="tokens">{chips}</div>', unsafe_allow_html=True)
            with st.expander("Token IDs"):
                st.code(str(ids), language="text")
    else:
        st.caption("See the individual characters used by V1. Hover a character to see its ID.")
        char_tokenizer = load_char_tokenizer()
        raw = st.text_area("Text to tokenize", value="FIRST CITIZEN:\nBefore we proceed any further.")
        clean = "".join(c for c in raw if c in char_tokenizer.stoi)
        if clean != raw:
            st.warning("Characters outside the model's vocabulary were removed.")
        if clean:
            ids = char_tokenizer.encode(clean)
            m1, m2 = st.columns(2)
            m1.metric("Characters", len(clean))
            m2.metric("Vocabulary", len(char_tokenizer.stoi))
            chips = "".join(
                f'<i title="ID {i}">{html.escape(char_tokenizer.itos[i]).replace(" ", "·").replace("\n", "↵")}</i> '
                for i in ids
            )
            st.markdown(f'<div class="tokens">{chips}</div>', unsafe_allow_html=True)

with tab_attn:
    st.caption("See which earlier tokens each token looks at. Future positions are always zero.")
    col1, col2, col3 = st.columns([2, 1, 1])
    sample = col1.text_input("Text to inspect", value="FIRST CITIZEN:\nSpeak, speak.", max_chars=cfg.block_size)
    layer_idx = col2.selectbox("Layer", range(cfg.n_layer))
    head_idx = col3.selectbox("Head", range(cfg.n_head))

    seq = sample if is_byte else "".join(c for c in sample if c in alphabet)
    token_ids = tokenizer.encode(seq)[-cfg.block_size:] if seq else []
    if len(token_ids) >= 2:
        ids = torch.tensor([token_ids], dtype=torch.long)
        weights = extract_attention_weights(generator, ids, layer_idx, head_idx).numpy()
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
    if history and history.get("step"):
        df = pd.DataFrame(
            {"Step": history["step"], "Train": history["train_loss"], "Validation": history["val_loss"]}
        )
        fig = px.line(df, x="Step", y=["Train", "Validation"], color_discrete_sequence=["#A3A39C", PINE])
        fig.add_hline(
            y=math.log(cfg.vocab_size), line_dash="dot", line_color=MUTED,
            annotation_text="Random guessing",
        )
        fig.update_layout(legend=dict(title="", orientation="h", y=1.08), yaxis_title="Loss")
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(gridcolor=LINE)
        style_figure(fig, 440)
    elif os.path.exists(curve := f"experiments/{version[:2].lower()}_loss_curve.png"):
        st.image(curve)
    else:
        st.info(f"This checkpoint has no training history. Run `{MODELS[version]['train']}` to record one.")
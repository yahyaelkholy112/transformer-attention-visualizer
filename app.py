import streamlit as st

from models.attention import (
    load_model,
    tokenize_text,
    get_tokens,
    extract_attention,
)
from visualization.heatmap import plot_attention_heatmap


MODEL_NAME = "bert-base-uncased"
NUM_LAYERS = 12
NUM_HEADS = 12
DEFAULT_TEXT = "I love Transformers"


st.set_page_config(
    page_title="Transformer Attention Visualizer",
    page_icon="🧠",
    layout="wide",
)


@st.cache_resource
def get_cached_model():
    return load_model()


def render_token_badges(tokens):
    token_badges = " ".join(
        [
            f"""
            <span style="
                display: inline-block;
                padding: 6px 10px;
                margin: 4px;
                border-radius: 8px;
                background-color: #f1f5f9;
                color: #0f172a;
                border: 1px solid #cbd5e1;
                font-family: monospace;
                font-size: 14px;
            ">
                {token}
            </span>
            """
            for token in tokens
        ]
    )

    st.markdown(
        token_badges,
        unsafe_allow_html=True,
    )


st.title("🧠 Transformer Attention Visualizer")

st.write(
    "An interactive app to visualize BERT Self-Attention across layers and heads."
)


with st.sidebar:
    st.header("⚙️ Controls")

    layer = st.selectbox(
        "Select Layer",
        list(range(NUM_LAYERS)),
        index=0,
    )

    head = st.selectbox(
        "Select Head",
        list(range(NUM_HEADS)),
        index=0,
    )

    st.divider()

    st.subheader("Model Info")
    st.write(f"Model: `{MODEL_NAME}`")
    st.write(f"Layers: `{NUM_LAYERS}`")
    st.write(f"Attention Heads: `{NUM_HEADS}`")

    st.divider()

    st.caption(
        "Rows = Query tokens\n\n"
        "Columns = Key tokens\n\n"
        "Higher values = Stronger attention"
    )


text = st.text_input(
    "Enter a sentence:",
    DEFAULT_TEXT,
)

visualize_button = st.button(
    "Visualize Attention",
    type="primary",
)


if visualize_button:
    tokenizer, model = get_cached_model()

    inputs = tokenize_text(tokenizer, text)
    tokens = get_tokens(tokenizer, inputs)

    attention_matrix = extract_attention(
        model=model,
        inputs=inputs,
        layer_index=layer,
        head_index=head,
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Number of Tokens", len(tokens))
    col2.metric("Selected Layer", layer)
    col3.metric("Selected Head", head)

    st.subheader("Tokens")
    render_token_badges(tokens)

    st.subheader(f"Attention Heatmap — Layer {layer}, Head {head}")

    fig = plot_attention_heatmap(
        attention_matrix,
        tokens,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
        },
    )

    st.info(
        "Each cell shows how much a Query token attends to a Key token. "
        "Higher values mean stronger attention."
    )
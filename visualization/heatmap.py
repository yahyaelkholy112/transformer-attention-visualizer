import plotly.graph_objects as go


COLOR_SCALE = "Viridis"

FIGURE_WIDTH = 600
FIGURE_HEIGHT = 500


def format_token_for_display(token):
    if token in ["[CLS]", "[SEP]"]:
        return token

    return token.capitalize()


def plot_attention_heatmap(attention_matrix, tokens):
    display_tokens = [
        format_token_for_display(token)
        for token in tokens
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=attention_matrix,
            x=display_tokens,
            y=display_tokens,
            colorscale=COLOR_SCALE,
            colorbar=dict(
                title="",
            ),
            hovertemplate=(
                "Query: %{y}<br>"
                "Key: %{x}<br>"
                "Attention: %{z:.3f}"
                "<extra></extra>"
            ),
            hoverongaps=False,
        )
    )

    fig.update_layout(
        title="BERT Self-Attention",
        title_x=0.5,
        width=FIGURE_WIDTH,
        height=FIGURE_HEIGHT,
        xaxis_title="Keys",
        yaxis_title="Queries",
        template="plotly_white",
        margin=dict(
            l=40,
            r=20,
            t=60,
            b=40,
        ),
    )

    fig.update_xaxes(
        tickangle=-45,
    )

    fig.update_yaxes(
        autorange="reversed",
    )

    return fig
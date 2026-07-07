from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "bert-base-uncased"


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(
        MODEL_NAME,
        output_attentions=True,
    )

    model.eval()

    return tokenizer, model


def tokenize_text(tokenizer, text):
    return tokenizer(
        text,
        return_tensors="pt",
    )


def get_tokens(tokenizer, inputs):
    token_ids = inputs["input_ids"][0]

    return tokenizer.convert_ids_to_tokens(token_ids)


def extract_attention(
    model,
    inputs,
    layer_index=0,
    head_index=0,
):
    outputs = model(**inputs)

    attention_matrix = outputs.attentions[layer_index][0][head_index]

    return attention_matrix.detach().numpy()
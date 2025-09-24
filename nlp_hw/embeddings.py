import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
import pandas as pd
from typing import Tuple


def load_embedding_model(model_choice: str = "bge") -> Tuple[AutoModel, AutoTokenizer, torch.device, str]:
    if model_choice == "bge":
        name = "BAAI/bge-m3"
    elif model_choice == "jina":
        name = "jinaai/jina-embeddings-v2-base-fa"
    else:
        raise ValueError("Invalid model choice. Choose 'bge' or 'jina'.")

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    return model, tokenizer, device, name


def _mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return (
        torch.sum(token_embeddings * input_mask_expanded, 1)
        / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    )


def generate_embeddings(texts, model, tokenizer, device: torch.device, batch_size: int = 16):
    all_embeddings = []
    text_list = texts.tolist() if isinstance(texts, pd.Series) else list(texts)

    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        encoded = tokenizer(batch, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model(**encoded)
        if "bge-m3" in getattr(model, "name_or_path", ""):
            embeddings = output.last_hidden_state[:, 0]
        else:
            embeddings = _mean_pooling(output, encoded["attention_mask"])
        all_embeddings.append(embeddings.detach().cpu().numpy())

    return np.vstack(all_embeddings) if all_embeddings else np.empty((0, 0))

import pandas as pd
from typing import Dict
from .embeddings import generate_embeddings


class TextClassifier:
    def __init__(self, embedding_model, embedding_tokenizer, device, ml_classifier, id_to_label_map: Dict[int, str]):
        self.model = embedding_model
        self.tokenizer = embedding_tokenizer
        self.device = device
        self.classifier = ml_classifier
        self.id_to_label = id_to_label_map

    def predict(self, text: str) -> str:
        series = pd.Series([text])
        emb = generate_embeddings(series, self.model, self.tokenizer, self.device, batch_size=1)
        pred_id = self.classifier.predict(emb)[0]
        return self.id_to_label[pred_id]

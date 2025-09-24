from datasets import load_dataset
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, Dict


def load_magazine_dataset():
    ds = load_dataset("MCINext/digikala-magazine")
    train = ds["train"]
    valid = ds["validation"]
    test = ds["test"]
    return train, valid, test


def prepare_labels(train_hf, valid_hf, test_hf):
    df_train = train_hf.to_pandas()
    df_valid = valid_hf.to_pandas()
    df_test = test_hf.to_pandas()

    label_encoder = LabelEncoder()
    label_encoder.fit(df_train["label"])

    df_train["label_id"] = label_encoder.transform(df_train["label"])
    df_valid["label_id"] = label_encoder.transform(df_valid["label"])
    df_test["label_id"] = label_encoder.transform(df_test["label"])

    X_train_text = df_train["content"]
    y_train = df_train["label_id"]
    X_valid_text = df_valid["content"]
    y_valid = df_valid["label_id"]
    X_test_text = df_test["content"]
    y_test = df_test["label_id"]

    id_to_label = {i: label for i, label in enumerate(label_encoder.classes_)}
    label_to_id = {label: i for i, label in id_to_label.items()}

    return (
        df_train,
        df_valid,
        df_test,
        X_train_text,
        y_train,
        X_valid_text,
        y_valid,
        X_test_text,
        y_test,
        id_to_label,
        label_to_id,
        label_encoder,
    )

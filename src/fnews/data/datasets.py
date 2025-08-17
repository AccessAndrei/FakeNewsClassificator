from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from .preprocess import preprocess_text
import torch
from torch.utils.data import Dataset

@dataclass
class DataPaths:
    fake_csv: str
    true_csv: str

def load_data(fake_path: str, true_path: str) -> pd.DataFrame:
    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)
    fake_df["label"] = 0
    true_df["label"] = 1
    df = pd.concat([fake_df, true_df], ignore_index=True)
    title = df.get("title", "").fillna("")
    text  = df.get("text", "").fillna("")
    df["text"] = (title + " " + text).astype(str)
    df = df[["text", "label"]].dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).apply(preprocess_text)
    return df

def split_data(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    X = df["text"]
    y = df["label"].astype(int)
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)

class HFDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length: int = 256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = int(self.labels[idx])
        enc = self.tok(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }

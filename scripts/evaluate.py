
#!/usr/bin/env python
from __future__ import annotations
import argparse, json
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from fnews.data.datasets import load_data, split_data, HFDataset
from fnews.models.hf_models import load_tokenizer
from transformers import AutoModelForSequenceClassification
import torch

def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate a saved HF classifier")
    ap.add_argument("--fake_csv", type=str, required=True)
    ap.add_argument("--true_csv", type=str, required=True)
    ap.add_argument("--model_dir", type=str, required=True, help="Path to saved model dir (with tokenizer)")
    ap.add_argument("--max_len", type=int, default=256)
    return ap.parse_args()

@torch.no_grad()
def main():
    args = parse_args()
    df = load_data(args.fake_csv, args.true_csv)
    X_train, X_test, y_train, y_test = split_data(df)

    tok = load_tokenizer(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()

    ds = HFDataset(X_test.tolist(), y_test.tolist(), tok, max_length=args.max_len)
    loader = torch.utils.data.DataLoader(ds, batch_size=32)

    preds, golds = [], []
    for batch in loader:
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        preds.append(logits.argmax(-1).cpu().numpy())
        golds.append(batch["labels"].cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(golds)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()

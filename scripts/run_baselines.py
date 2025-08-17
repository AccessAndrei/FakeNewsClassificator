
#!/usr/bin/env python
from __future__ import annotations
import argparse
from fnews.utils.seed import set_seed
from fnews.data.datasets import load_data, split_data
from fnews.baselines.linear import run_baseline

def parse_args():
    ap = argparse.ArgumentParser(description="Run sklearn baselines (BoW / TF-IDF)")
    ap.add_argument("--fake_csv", type=str, required=True)
    ap.add_argument("--true_csv", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    df = load_data(args.fake_csv, args.true_csv)
    X_train, X_test, y_train, y_test = split_data(df)

    for name, tfidf in [("LogReg+BoW", False), ("LogReg+TFIDF", True)]:
        res = run_baseline(name, X_train, y_train, X_test, y_test, use_tfidf=tfidf)
        print(f"{res.name}: acc={res.accuracy:.4f}  f1_macro={res.f1_macro:.4f}  f1_weighted={res.f1_weighted:.4f}")

if __name__ == "__main__":
    main()

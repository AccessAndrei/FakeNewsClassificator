
from __future__ import annotations
import argparse
from fnews.utils.seed import set_seed
from fnews.utils.logging_utils import setup_logging
from fnews.data.datasets import load_data, split_data, HFDataset
from fnews.models.hf_models import load_tokenizer, load_cls_model
from fnews.training.hf_trainer import HFTrainConfig, train_and_eval

def parse_args():
    ap = argparse.ArgumentParser(description="Train BERT/RoBERTa classifier on FakeNews dataset")
    ap.add_argument("--fake_csv", type=str, required=True, help="Path to Fake.csv")
    ap.add_argument("--true_csv", type=str, required=True, help="Path to True.csv")
    ap.add_argument("--model_name", type=str, default="bert-base-uncased", help="HF model name (bert-base-uncased, roberta-base, etc.)")
    ap.add_argument("--output_dir", type=str, default="./outputs")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true")
    return ap.parse_args()

def main():
    args = parse_args()
    logger = setup_logging(args.output_dir)
    set_seed(args.seed)

    logger.info("Loading data...")
    df = load_data(args.fake_csv, args.true_csv)
    X_train, X_test, y_train, y_test = split_data(df)

    logger.info(f"Tokenizer/Model: {args.model_name}")
    tok = load_tokenizer(args.model_name)
    model = load_cls_model(args.model_name, num_labels=2)

    train_ds = HFDataset(X_train.tolist(), y_train.tolist(), tok, max_length=args.max_len)
    eval_ds  = HFDataset(X_test.tolist(),  y_test.tolist(),  tok, max_length=args.max_len)

    cfg = HFTrainConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr,
        fp16=args.fp16,
        seed=args.seed,
    )

    logger.info("Training...")
    metrics = train_and_eval(model, tok, train_ds, eval_ds, cfg)
    logger.info(f"Done. Metrics: {metrics}")

if __name__ == "__main__":
    main()

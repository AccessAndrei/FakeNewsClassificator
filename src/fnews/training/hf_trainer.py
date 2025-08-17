from dataclasses import dataclass
from typing import Dict
import numpy as np
from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, f1_score

@dataclass
class HFTrainConfig:
    output_dir: str = "./results"
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    learning_rate: float = 5e-5
    weight_decay: float = 0.0
    warmup_ratio: float = 0.0
    logging_steps: int = 50
    eval_steps: int = 200
    save_steps: int = 200
    max_steps: int = -1
    seed: int = 42
    fp16: bool = False

def build_training_args(cfg: HFTrainConfig) -> TrainingArguments:
    return TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        evaluation_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",
        seed=cfg.seed,
        fp16=cfg.fp16,
    )

def metrics_fn(eval_pred) -> Dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }

def train_and_eval(model, tokenizer, train_ds, eval_ds, cfg: HFTrainConfig):
    args = build_training_args(cfg)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        compute_metrics=metrics_fn,
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    return metrics

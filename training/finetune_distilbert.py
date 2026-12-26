"""Run on a free Colab or Kaggle GPU: pip install transformers datasets torch accelerate
python training/finetune_distilbert.py data/arena.jsonl data/own.jsonl
"""
import sys
import time

import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainingArguments)

from train_router import evaluate_baselines, read_jsonl, report, split_rows, tune_threshold

parts = split_rows([r for path in sys.argv[1:] for r in read_jsonl(path)])
name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)


def encode(rows):
    data = Dataset.from_dict({"text": [r["prompt"] for r in rows], "label": [r["y"] for r in rows]})
    return data.map(lambda b: tokenizer(b["text"], truncation=True, max_length=256), batched=True)


trainer = Trainer(
    model=AutoModelForSequenceClassification.from_pretrained(name, num_labels=2),
    args=TrainingArguments("models/distilbert", num_train_epochs=3, per_device_train_batch_size=16,
                           learning_rate=2e-5, weight_decay=0.01, report_to="none", save_strategy="no"),
    train_dataset=encode(parts["train"]), processing_class=tokenizer)
trainer.train()


def prob(rows):
    return torch.softmax(torch.tensor(trainer.predict(encode(rows)).predictions), 1)[:, 1].numpy()


val, test = parts["val"], parts["test"]
evaluate_baselines(val, test, 0.8)
threshold = tune_threshold(val, prob(val), 0.8)
start = time.perf_counter()
scores = prob(test)
report("DistilBERT", test, scores, threshold, (time.perf_counter() - start) * 1000 / len(test))
trainer.save_model("models/distilbert")

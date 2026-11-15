"""Fine-tune DistilBERT for clause type OR risk level (same script, different CSVs).

Clause type (100 classes):
  python scripts/train_bert.py --train data/ledgar_train.csv --val data/ledgar_val.csv \
         --test data/ledgar_test.csv --out models/clause_bert
Risk head (3 classes):
  python scripts/train_bert.py --train data/risk_train.csv --val data/risk_val.csv \
         --test data/risk_test.csv --out models/risk_bert
"""
import argparse, inspect, json
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--val", required=True)
ap.add_argument("--test", required=True);  ap.add_argument("--out", required=True)
ap.add_argument("--model", default="distilbert-base-uncased")
ap.add_argument("--epochs", type=float, default=3); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-5);  ap.add_argument("--max_len", type=int, default=128)
a = ap.parse_args()

train, val, test = (pd.read_csv(p) for p in (a.train, a.val, a.test))
labels = sorted(train["label"].unique())
l2i = {l: i for i, l in enumerate(labels)}
i2l = {i: l for l, i in l2i.items()}

tok = AutoTokenizer.from_pretrained(a.model)
def prep(df):
    df = df[df["label"].isin(l2i)].copy()
    df["labels"] = df["label"].map(l2i)
    ds = Dataset.from_pandas(df[["text", "labels"]].reset_index(drop=True))
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=a.max_len), batched=True,
                  remove_columns=["text"])
dtrain, dval, dtest = prep(train), prep(val), prep(test)

model = AutoModelForSequenceClassification.from_pretrained(
    a.model, num_labels=len(labels), id2label=i2l, label2id=l2i)

def metrics(p):
    pred = p.predictions.argmax(-1)
    return {"accuracy": accuracy_score(p.label_ids, pred),
            "macro_f1": f1_score(p.label_ids, pred, average="macro")}

strategy = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters \
    else "evaluation_strategy"
_p = inspect.signature(TrainingArguments.__init__).parameters
WARM = {'warmup_ratio': 0.06} if 'warmup_ratio' in _p else {'warmup_steps': 0.06}
args = TrainingArguments(
    output_dir=a.out + "_ckpt", num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
    per_device_eval_batch_size=a.bs * 2, learning_rate=a.lr, weight_decay=0.01, **WARM,
    fp16=torch.cuda.is_available(), save_strategy="epoch", load_best_model_at_end=True,
    metric_for_best_model="macro_f1", save_total_limit=1, logging_steps=100, report_to="none",
    **{strategy: "epoch"})
trainer = Trainer(model=model, args=args, train_dataset=dtrain, eval_dataset=dval,
                  data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()

res = trainer.evaluate(dtest, metric_key_prefix="test")
print(res)
trainer.save_model(a.out); tok.save_pretrained(a.out)
json.dump(res, open(f"{a.out}/test_metrics.json", "w"), indent=2)
print("saved", a.out)

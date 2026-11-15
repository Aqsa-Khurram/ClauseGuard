"""Fine-tune FLAN-T5-small on data/simplify_train.csv (source,target)."""
import argparse, inspect
import pandas as pd, torch
from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clauseguard.config import BASE_SIMPLIFIER, SIMPLIFY_PREFIX

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="data/simplify_train.csv")
ap.add_argument("--out", default="models/simplifier")
ap.add_argument("--model", default=BASE_SIMPLIFIER)
ap.add_argument("--epochs", type=float, default=5); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-4)
a = ap.parse_args()

df = pd.read_csv(a.train).dropna()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSeq2SeqLM.from_pretrained(a.model)

def enc(b):
    x = tok([SIMPLIFY_PREFIX + s for s in b["source"]], truncation=True, max_length=256)
    x["labels"] = tok(text_target=b["target"], truncation=True, max_length=128)["input_ids"]
    return x
ds = Dataset.from_pandas(df).map(enc, batched=True, remove_columns=list(df.columns))

_p = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
WARM = {'warmup_ratio': 0.05} if 'warmup_ratio' in _p else {'warmup_steps': 0.05}
args = Seq2SeqTrainingArguments(
    output_dir=a.out + "_ckpt", num_train_epochs=a.epochs, per_device_train_batch_size=a.bs,
    learning_rate=a.lr, weight_decay=0.01, **WARM, save_strategy="no",
    logging_steps=50, report_to="none", fp16=False)   # T5 is unstable in fp16
Seq2SeqTrainer(model=model, args=args, train_dataset=ds,
               data_collator=DataCollatorForSeq2Seq(tok, model=model)).train()
model.save_pretrained(a.out); tok.save_pretrained(a.out)
print("saved", a.out)

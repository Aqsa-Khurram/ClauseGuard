"""Does averaging DistilBERT with the TF-IDF baseline beat either one alone?

The mixing weight is chosen on the VALIDATION set (never on the test set), then everything is scored on the
test set split into CLEAN (no near-copy in train) and LEAKED, as in evaluate_clean.py.

    python scripts/ensemble_eval.py
Needs data/ledgar_{train,val,test}.csv, models/clause_bert and (optionally) models/baseline_clause.joblib.
Use --bert models/clause_bert_legal to test a different BERT model.
"""
import argparse, os, re, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

norm = lambda t: re.sub(r"\W+", " ", str(t).lower()).strip()


def leak_flags(test_texts, train_texts, thresh=0.85):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32).fit(list(test_texts) + list(train_texts))
    Xtr = vec.transform(train_texts).T.tocsc()
    Xte = vec.transform(test_texts)
    sim = np.zeros(Xte.shape[0], dtype=np.float32)
    for i in range(0, Xte.shape[0], 100):
        sim[i:i + 100] = (Xte[i:i + 100] @ Xtr).max(axis=1).toarray().ravel()
        if (i // 100) % 20 == 0:
            print(f"   leak check {i}/{Xte.shape[0]}", flush=True)
    exact = pd.Series(list(test_texts)).map(norm).isin(set(pd.Series(list(train_texts)).map(norm))).to_numpy()
    return (sim >= thresh) | exact


def bert_probs(texts, model_dir, classes, bs=32, max_len=256):
    """Class probabilities from a fine-tuned BERT, columns ordered like `classes`."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    l2i = model.config.label2id
    cols = [l2i[c] for c in classes]
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])               # similar lengths together = less padding
    out = np.zeros((len(texts), len(classes)), dtype=np.float32)
    for b, i in enumerate(range(0, len(texts), bs)):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=-1).numpy()
        out[idx] = p[:, cols]
        if b % 40 == 0:
            print(f"   BERT {i}/{len(texts)}", flush=True)
    return out


def combine(p_bert, p_tfidf, w):
    return w * p_bert + (1 - w) * p_tfidf


def pick_weight(y, classes, p_bert, p_tfidf, grid=np.linspace(0, 1, 11)):
    best = max(grid, key=lambda w: accuracy_score(y, np.asarray(classes)[combine(p_bert, p_tfidf, w).argmax(1)]))
    return float(best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/ledgar_train.csv"); ap.add_argument("--val", default="data/ledgar_val.csv")
    ap.add_argument("--test", default="data/ledgar_test.csv")
    ap.add_argument("--bert", default="models/clause_bert"); ap.add_argument("--baseline", default="models/baseline_clause.joblib")
    ap.add_argument("--val_sample", type=int, default=3000); ap.add_argument("--sample", type=int, default=0, help="test clauses (0 = all)")
    ap.add_argument("--max_len", type=int, default=256)
    a = ap.parse_args()

    train = pd.read_csv(a.train).dropna(); val = pd.read_csv(a.val).dropna(); test = pd.read_csv(a.test).dropna()
    if len(val) > a.val_sample: val = val.sample(a.val_sample, random_state=0)
    if a.sample and len(test) > a.sample: test = test.sample(a.sample, random_state=0)
    val, test = val.reset_index(drop=True), test.reset_index(drop=True)

    if os.path.exists(a.baseline):
        base = joblib.load(a.baseline)
    else:
        print("baseline file not found, training TF-IDF + LogReg ...", flush=True)
        base = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                             LogisticRegression(max_iter=1000, C=5)).fit(train.text, train.label)
    classes = list(base.classes_)

    print("validation set: choosing the mixing weight ...", flush=True)
    pt_val, pb_val = base.predict_proba(val.text), bert_probs(val.text, a.bert, classes, max_len=a.max_len)
    w = pick_weight(val.label.to_numpy(), classes, pb_val, pt_val)
    print(f"chosen weight for BERT: {w:.1f}  (TF-IDF gets {1 - w:.1f})", flush=True)

    print("test set ...", flush=True)
    pt, pb = base.predict_proba(test.text), bert_probs(test.text, a.bert, classes, max_len=a.max_len)
    cls = np.asarray(classes)
    preds = {"TF-IDF + LogReg": cls[pt.argmax(1)], "BERT": cls[pb.argmax(1)], f"Ensemble (w={w:.1f})": cls[combine(pb, pt, w).argmax(1)]}

    print("finding near-copies of test clauses in train ...", flush=True)
    leaked = leak_flags(test.text.tolist(), train.text.tolist())
    y = test.label.to_numpy()
    rows = []
    for name, p in preds.items():
        for part, m in [("ALL", np.ones(len(y), bool)), ("CLEAN (new wording)", ~leaked), ("LEAKED (repeated)", leaked)]:
            rows.append({"model": name, "test part": part, "n": int(m.sum()),
                         "accuracy": round(accuracy_score(y[m], p[m]), 3),
                         "macro F1": round(f1_score(y[m], p[m], average="macro", zero_division=0), 3)})
    res = pd.DataFrame(rows)
    print("\n" + res.to_string(index=False))
    res.to_csv("data/ensemble_results.csv", index=False)
    print("\nSaved data/ensemble_results.csv. Compare the CLEAN rows: that is the honest comparison.")
    Path("models").mkdir(exist_ok=True)
    pd.Series({"bert_weight": w, "bert_dir": a.bert}).to_json("models/ensemble.json")


if __name__ == "__main__":
    main()

"""Re-score the clause-type models on LEDGAR test clauses that do / don't also appear in training.

LEDGAR is full of near-identical boilerplate, so a plain test score is inflated. This script splits the
test clauses into CLEAN (no near-copy in train) and LEAKED, and scores both models on each part.

    python scripts/evaluate_clean.py --sample 3000
Needs data/ledgar_train.csv and data/ledgar_test.csv (python scripts/prepare_data.py).
--bert models/clause_bert is your fine-tuned model; --baseline models/baseline_clause.joblib is optional
(if the file is missing, a TF-IDF + LogReg baseline is trained from the train CSV, which takes a few minutes).
"""
import argparse, os, re, sys
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="data/ledgar_train.csv"); ap.add_argument("--test", default="data/ledgar_test.csv")
ap.add_argument("--bert", default="models/clause_bert"); ap.add_argument("--baseline", default="models/baseline_clause.joblib")
ap.add_argument("--sample", type=int, default=3000, help="test clauses to use (0 = all; slower)")
ap.add_argument("--thresh", type=float, default=0.85)
a = ap.parse_args()

norm = lambda t: re.sub(r"\W+", " ", str(t).lower()).strip()
train = pd.read_csv(a.train).dropna()
test = pd.read_csv(a.test).dropna()
if a.sample and len(test) > a.sample:
    test = test.sample(a.sample, random_state=0)
test = test.reset_index(drop=True)

# 1. which test clauses have a copy in train?
print(f"finding near-duplicates for {len(test)} test clauses against {len(train)} training clauses ...", flush=True)
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, dtype=np.float32).fit(test.text.tolist() + train.text.tolist())
Xtr = vec.transform(train.text).T.tocsc()
Xte = vec.transform(test.text)
sim = np.zeros(len(test), dtype=np.float32)
for i in range(0, len(test), 100):
    sim[i:i + 100] = (Xte[i:i + 100] @ Xtr).max(axis=1).toarray().ravel()
    if (i // 100) % 10 == 0:
        print(f"   {i}/{len(test)}", flush=True)
exact = test.text.map(norm).isin(set(train.text.map(norm)))
leaked = (sim >= a.thresh) | exact
print(f"leaked: {leaked.sum()} of {len(test)} ({leaked.mean():.1%});  clean: {(~leaked).sum()}")

# 2. predictions
preds = {}
if os.path.exists(a.baseline):
    base = joblib.load(a.baseline)
else:
    print("baseline file not found, training TF-IDF + LogReg on the train CSV ...", flush=True)
    base = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=1000, C=5)).fit(train.text, train.label)
preds["TF-IDF + LogReg"] = base.predict(test.text)
if a.bert.lower() != "none" and os.path.isdir(a.bert):
    from clauseguard.models import HFClassifier
    print("running DistilBERT (CPU can take a few minutes) ...", flush=True)
    preds["DistilBERT"] = [l for l, _ in HFClassifier(a.bert).predict(test.text.tolist())]
else:
    print("(BERT model folder not found or disabled: scoring the baseline only)")

# 3. scores
y = test.label.to_numpy()
rows = []
for name, p in preds.items():
    p = np.asarray(p)
    for part, mask in [("ALL test clauses", np.ones(len(y), bool)), ("CLEAN (no copy in train)", ~leaked.to_numpy()),
                       ("LEAKED (copy in train)", leaked.to_numpy())]:
        if mask.sum() == 0:
            continue
        rows.append({"model": name, "test part": part, "n": int(mask.sum()),
                     "accuracy": round(accuracy_score(y[mask], p[mask]), 3),
                     "macro F1": round(f1_score(y[mask], p[mask], average="macro", zero_division=0), 3)})
res = pd.DataFrame(rows)
print("\n" + res.to_string(index=False))
res.to_csv("data/clean_vs_leaked_results.csv", index=False)
print("\nSaved data/clean_vs_leaked_results.csv")
print("Read it like this: if a model scores much lower on CLEAN than on ALL, its headline score was inflated by repeated boilerplate.")
print("Macro F1 on a few thousand clauses is noisy (100 classes); accuracy is the steadier number.")

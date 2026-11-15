"""Baseline from the proposal: TF-IDF + Logistic Regression.

  python scripts/train_baseline.py --train data/ledgar_train.csv --test data/ledgar_test.csv --out models/baseline_clause.joblib
  python scripts/train_baseline.py --train data/risk_train.csv   --test data/risk_test.csv   --out models/baseline_risk.joblib
"""
import argparse, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--test", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

train, test = pd.read_csv(a.train), pd.read_csv(a.test)
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                      LogisticRegression(max_iter=1000, C=5))
model.fit(train["text"], train["label"])
pred = model.predict(test["text"])
print("Macro F1:", round(f1_score(test["label"], pred, average="macro"), 4))
joblib.dump(model, a.out)
print("saved", a.out)

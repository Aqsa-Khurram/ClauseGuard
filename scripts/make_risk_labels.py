"""Build the risk-classification dataset (low / medium / high).

There is no public 'risk' label set, so we bootstrap with weak supervision:
the keyword rules in clauseguard/rules.py plus a bump for clause types that are
usually one-sided (indemnity, termination, non-compete...). The BERT risk model
then learns to generalise beyond the exact keywords.

!! Weak labels are noisy. Always evaluate on your own HAND-LABELLED contracts
   (data/risk_hand_labeled.csv) and, if you can, mix some of them into training.

    python scripts/make_risk_labels.py
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clauseguard import rules

RISKY_TYPES = ("indemn", "terminat", "waiver", "non-compet", "competition", "liquidated",
               "liabilit", "penalt", "exclusiv", "assign", "arbitrat", "forfeit")
MAX_LOW_RATIO = 3          # keep at most 3 low rows per medium/high row in train


def weak_label(text, clause_type):
    level, _ = rules.risk_score(text)
    score = {"low": 0, "medium": 1, "high": 3}[level]
    if any(k in clause_type.lower() for k in RISKY_TYPES):
        score += 1
    return "high" if score >= 3 else "medium" if score >= 1 else "low"


for split in ("train", "val", "test"):
    df = pd.read_csv(f"data/ledgar_{split}.csv")
    df["label"] = [weak_label(t, l) for t, l in zip(df["text"], df["label"])]
    if split == "train":
        rest = df[df.label != "low"]
        low = df[df.label == "low"].sample(n=min((df.label == "low").sum(), MAX_LOW_RATIO * len(rest)),
                                           random_state=0)
        df = pd.concat([rest, low]).sample(frac=1, random_state=0)
    df.to_csv(f"data/risk_{split}.csv", index=False)
    print(split, len(df), dict(df.label.value_counts()))

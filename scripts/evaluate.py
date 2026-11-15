"""All the evaluations from the proposal. Run each after its model is trained.

  classification  macro F1 / precision / recall: BERT vs TF-IDF+LR (vs keyword rules for risk)
  anomaly         AUC-ROC: autoencoder vs Isolation Forest
  simplify        ROUGE-L + Flesch reading ease: fine-tuned vs un-tuned FLAN-T5
  rag             Recall@k: dense (SBERT) retrieval vs BM25

Examples:
  python scripts/evaluate.py classification --test data/ledgar_test.csv --model_dir models/clause_bert --baseline models/baseline_clause.joblib
  python scripts/evaluate.py classification --test data/risk_hand_labeled.csv --model_dir models/risk_bert --baseline models/baseline_risk.joblib --rules
  python scripts/evaluate.py anomaly
  python scripts/evaluate.py simplify
  python scripts/evaluate.py rag
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clauseguard import rules
from clauseguard.config import ANOMALY_DIR, SIMPLIFIER_DIR
from clauseguard.segment import segment_clauses

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
c = sub.add_parser("classification")
c.add_argument("--test", required=True); c.add_argument("--model_dir", required=True)
c.add_argument("--baseline"); c.add_argument("--rules", action="store_true")
c.add_argument("--hybrid", action="store_true", help="risk only: higher of BERT and keyword rules")
an = sub.add_parser("anomaly")
an.add_argument("--eval", default="data/anomaly_seed.csv"); an.add_argument("--train", default="data/ledgar_train.csv")
an.add_argument("--max", type=int, default=20000)
s = sub.add_parser("simplify"); s.add_argument("--test", default="data/simplify_test.csv")
r = sub.add_parser("rag"); r.add_argument("--eval", default="data/rag_eval.csv")
a = ap.parse_args()


def report(name, y, pred):
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    p, rc, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    print(f"{name:28s} macroF1={f:.3f}  precision={p:.3f}  recall={rc:.3f}  acc={accuracy_score(y, pred):.3f}")
    return f


if a.cmd == "classification":
    import joblib
    from clauseguard.models import HFClassifier
    df = pd.read_csv(a.test).dropna()
    y = df["label"].tolist()
    bert = [l for l, _ in HFClassifier(a.model_dir).predict(df["text"].tolist())]
    report("BERT", y, bert)
    if a.hybrid:
        o = {"low": 0, "medium": 1, "high": 2}
        report("Hybrid (BERT + rules)", y, [max(b, rules.risk_score(t)[0], key=o.get) for b, t in zip(bert, df["text"])])
    if a.baseline:
        report("TF-IDF + LogReg", y, joblib.load(a.baseline).predict(df["text"]))
    if a.rules:
        report("Keyword rules", y, [rules.risk_score(t)[0] for t in df["text"]])

elif a.cmd == "anomaly":
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import roc_auc_score
    from clauseguard.anomaly import AnomalyDetector
    from clauseguard.embeddings import embed
    ev = pd.read_csv(a.eval)
    ae = AnomalyDetector(ANOMALY_DIR)
    ae_scores = [ratio for ratio, _ in ae.score(ev["text"].tolist())]
    print(f"Autoencoder      AUC-ROC = {roc_auc_score(ev['is_unusual'], ae_scores):.3f}")
    train = pd.read_csv(a.train)["text"].dropna().sample(frac=1, random_state=0).tolist()[:a.max]
    iso = IsolationForest(n_estimators=200, random_state=0).fit(embed(train))
    iso_scores = -iso.decision_function(embed(ev["text"].tolist()))
    print(f"Isolation Forest AUC-ROC = {roc_auc_score(ev['is_unusual'], iso_scores):.3f}")

elif a.cmd == "simplify":
    import textstat
    from rouge_score import rouge_scorer
    from clauseguard.simplify import Simplifier
    df = pd.read_csv(a.test)
    src, ref = df["source"].tolist(), df["target"].tolist()
    outs = {"fine-tuned": Simplifier(SIMPLIFIER_DIR).simplify(src),
            "un-tuned base": Simplifier(Path("__none__")).simplify(src)}
    sc = rouge_scorer.RougeScorer(["rougeL"])
    print(f"{'system':16s} ROUGE-L   Flesch-ease (higher = easier)")
    print(f"{'original clause':16s} {'-':8s}  {np.mean([textstat.flesch_reading_ease(t) for t in src]):.1f}")
    print(f"{'human reference':16s} {'-':8s}  {np.mean([textstat.flesch_reading_ease(t) for t in ref]):.1f}")
    for name, o in outs.items():
        rl = np.mean([sc.score(rf, p)["rougeL"].fmeasure for rf, p in zip(ref, o)])
        print(f"{name:16s} {rl:.3f}    {np.mean([textstat.flesch_reading_ease(t) for t in o]):.1f}")
    import difflib
    for name, o in outs.items():
        copies = np.mean([difflib.SequenceMatcher(None, a_.lower(), b_.lower()).ratio() > 0.9 for a_, b_ in zip(src, o)])
        print(f"{name:16s} copies the input in {copies:.0%} of cases")
    pd.DataFrame({"source": src, "reference": ref, **{k: v for k, v in outs.items()}}).to_csv(
        "data/simplify_outputs_for_human_rating.csv", index=False)
    print("Wrote data/simplify_outputs_for_human_rating.csv  -> rate each output 1-5 for your 'human rating'.")

elif a.cmd == "rag":
    from rank_bm25 import BM25Okapi
    from clauseguard.rag import DocIndex
    import re
    ev = pd.read_csv(a.eval)
    tokenize = lambda t: re.findall(r"\w+", t.lower())
    hits = {"dense": {1: 0, 3: 0}, "bm25": {1: 0, 3: 0}}
    for contract, grp in ev.groupby("contract"):
        clauses = segment_clauses(Path(contract).read_text(encoding="utf-8"))
        dense = DocIndex(clauses)
        print(f"[{contract}] dense retrieval mode: {dense.mode}")
        bm = BM25Okapi([tokenize(c_["text"]) for c_ in clauses])
        for _, row in grp.iterrows():
            gold = row["gold"].lower()
            d = [h["text"].lower() for h in dense.search(row["question"], k=3)]
            scores = bm.get_scores(tokenize(row["question"]))
            b = [clauses[i]["text"].lower() for i in np.argsort(-scores)[:3]]
            for k in (1, 3):
                hits["dense"][k] += any(gold in t for t in d[:k])
                hits["bm25"][k] += any(gold in t for t in b[:k])
    n = len(ev)
    for name, h in hits.items():
        print(f"{name:6s} Recall@1 = {h[1]/n:.2f}   Recall@3 = {h[3]/n:.2f}   (n={n})")
    print("Faithfulness (manual): ask each question in the app and check the answer against the cited clauses.")

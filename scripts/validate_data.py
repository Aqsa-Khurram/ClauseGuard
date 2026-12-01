"""Data validity checks.   Run from the project folder.

  python scripts/validate_data.py audit                      # stats + train/test leakage, writes data/data_validation_report.md
  python scripts/validate_data.py sheet --src data/risk_hand_labeled.csv --out data/annotation_sheet.csv
        -> a shuffled sheet WITHOUT labels for a second annotator to fill in (column: label)
  python scripts/validate_data.py agreement data/risk_hand_labeled.csv data/annotation_sheet_filled.csv
        -> accuracy and Cohen's kappa between the two annotators
"""
import argparse, os, re, sys
import numpy as np, pandas as pd

# name -> (path, text column, label column or None)
DATA = {
    "LEDGAR train":                 ("data/ledgar_train.csv", "text", "label"),
    "LEDGAR test":                  ("data/ledgar_test.csv", "text", "label"),
    "Risk train v2 (weak+generated)": ("data/risk_train_v2.csv", "text", "label"),
    "Generated clauses (Qwen)":     ("data/personal_clauses.csv", "text", "label"),
    "Risk hand-labelled (TEST)":    ("data/risk_hand_labeled.csv", "text", "label"),
    "Anomaly seed (TEST)":          ("data/anomaly_seed.csv", "text", "is_unusual"),
    "Simplify train":               ("data/simplify_train.csv", "source", None),
    "Simplify test":                ("data/simplify_test.csv", "source", None),
}
# test set -> training sets it must NOT overlap with
LEAK = {
    "LEDGAR test": ["LEDGAR train"],
    "Risk hand-labelled (TEST)": ["Risk train v2 (weak+generated)", "Generated clauses (Qwen)", "LEDGAR train"],
    "Anomaly seed (TEST)": ["Risk train v2 (weak+generated)", "Generated clauses (Qwen)", "LEDGAR train"],
    "Simplify test": ["Simplify train"],
}
NEAR = 0.85


def norm(t):
    return re.sub(r"\W+", " ", str(t).lower()).strip()


def load(name):
    path, tcol, lcol = DATA[name]
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def audit():
    from sklearn.feature_extraction.text import TfidfVectorizer
    lines = ["# Data validation report", ""]
    frames = {}
    lines += ["## 1. Basic checks", "", "| Dataset | Rows | Empty | Duplicates | Avg words | Labels |", "|---|---|---|---|---|---|"]
    for name, (path, tcol, lcol) in DATA.items():
        df = load(name)
        if df is None:
            lines.append(f"| {name} | *file not found* | | | | |")
            continue
        frames[name] = df
        t = df[tcol].astype(str)
        empty = int((t.str.strip().str.len() < 5).sum())
        dup = int(t.map(norm).duplicated().sum())
        words = t.str.split().str.len().mean()
        lab = ""
        if lcol:
            vc = df[lcol].value_counts()
            lab = ", ".join(f"{k}:{v}" for k, v in vc.head(5).items()) + (" ..." if len(vc) > 5 else "")
        lines.append(f"| {name} | {len(df)} | {empty} | {dup} | {words:.0f} | {lab} |")

    lines += ["", f"## 2. Leakage: test items found in training data (exact, or similarity >= {NEAR})", ""]
    for test, trains in LEAK.items():
        if test not in frames:
            continue
        tcol = DATA[test][1]
        te = frames[test][tcol].astype(str).tolist()
        if len(te) > 2000:
            te = list(pd.Series(te).sample(2000, random_state=0))
        for tr_name in trains:
            if tr_name not in frames:
                continue
            tr = frames[tr_name][DATA[tr_name][1]].astype(str)
            if len(tr) > 30000:
                tr = tr.sample(30000, random_state=0)
            tr = tr.tolist()
            exact = len({norm(x) for x in te} & {norm(x) for x in tr})
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(te + tr)
            sim = (vec.transform(te) @ vec.transform(tr).T).max(axis=1).toarray().ravel()
            near = int((sim >= NEAR).sum())
            flag = "OK" if exact == 0 and near == 0 else "**CHECK**"
            lines.append(f"- {test} vs {tr_name}: exact={exact}, near-duplicate={near} of {len(te)} -> {flag}")
            if near:
                for i in np.argsort(-sim)[:3]:
                    lines.append(f"    - ({sim[i]:.2f}) {te[i][:110]}")
    lines += ["", "## 3. Provenance (fill in by hand)", "",
              "- Who wrote / labelled each TEST set? (the hand-labelled, anomaly and rewrite test sets were AI-written)",
              "- Second annotator agreement (Cohen's kappa): run `agreement` below",
              "- Share of a 100-row random sample of generated clauses whose label you would change: ____ %",
              "- Real, anonymised contracts used for evaluation: ____"]
    out = "\n".join(lines)
    print(out)
    open("data/data_validation_report.md", "w").write(out)
    print("\nSaved data/data_validation_report.md")


def sheet(src, out):
    df = pd.read_csv(src)
    df = df[["text"]].sample(frac=1, random_state=42).reset_index(drop=True)
    df["label"] = ""
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df)} rows). Give it to the second annotator: fill the label column with low / medium / high.")


def agreement(a_path, b_path):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
    a, b = pd.read_csv(a_path), pd.read_csv(b_path)
    a["key"] = a.text.astype(str).str.strip().str.lower()
    b["key"] = b.text.astype(str).str.strip().str.lower()
    m = a.merge(b[["key", "label"]], on="key", suffixes=("_a", "_b")).dropna(subset=["label_a", "label_b"])
    m = m[m.label_b.astype(str).str.strip() != ""]
    order = ["low", "medium", "high"]
    ya, yb = m.label_a.str.lower().str.strip(), m.label_b.str.lower().str.strip()
    print(f"{len(m)} clauses labelled by both")
    print(f"Raw agreement: {accuracy_score(ya, yb):.1%}")
    print(f"Cohen's kappa:          {cohen_kappa_score(ya, yb, labels=order):.2f}")
    print(f"Cohen's kappa (linear): {cohen_kappa_score(ya, yb, labels=order, weights='linear'):.2f}   (counts low-vs-high as worse than low-vs-medium)")
    print("Confusion (rows = annotator A, cols = annotator B):")
    print(pd.DataFrame(confusion_matrix(ya, yb, labels=order), index=order, columns=order))
    print("\nDisagreements to discuss:")
    for _, r in m[ya != yb].iterrows():
        print(f"- A={r.label_a} B={r.label_b} | {r.text[:120]}")
    print("\nRule of thumb for kappa: <0.4 weak, 0.4-0.6 moderate, 0.6-0.8 substantial, >0.8 almost perfect.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    s = sub.add_parser("sheet"); s.add_argument("--src", default="data/risk_hand_labeled.csv"); s.add_argument("--out", default="data/annotation_sheet.csv")
    g = sub.add_parser("agreement"); g.add_argument("a"); g.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "audit": audit()
    elif a.cmd == "sheet": sheet(a.src, a.out)
    else: agreement(a.a, a.b)
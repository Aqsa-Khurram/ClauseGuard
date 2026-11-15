"""Download LEDGAR (100 clause-type labels, ~80k provisions) and save as CSV.
    python scripts/prepare_data.py
Writes data/ledgar_{train,val,test}.csv with columns: text,label
"""
from datasets import load_dataset

ATTEMPTS = [
    dict(path="coastalcph/lex_glue", name="ledgar"),
    dict(path="coastalcph/lex_glue", name="ledgar", revision="refs/convert/parquet"),
    dict(path="lex_glue", name="ledgar", revision="refs/convert/parquet"),
]

ds, errors = None, []
for kw in ATTEMPTS:
    try:
        ds = load_dataset(**kw)
        print("loaded with", kw)
        break
    except Exception as e:
        errors.append(f"{kw}: {type(e).__name__}: {str(e)[:200]}")
if ds is None:
    raise SystemExit("Could not download LEDGAR:\n" + "\n".join(errors))

feat = ds["train"].features["label"]
names = getattr(feat, "names", None)
for split, out in [("train", "train"), ("validation", "val"), ("test", "test")]:
    df = ds[split].to_pandas()
    if names:
        df["label"] = df["label"].map(lambda i: names[i])
    df[["text", "label"]].to_csv(f"data/ledgar_{out}.csv", index=False)
    print(out, len(df), "rows,", df["label"].nunique(), "labels")

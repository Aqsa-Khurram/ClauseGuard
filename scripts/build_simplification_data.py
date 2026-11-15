"""Build (legalese -> plain English) pairs to fine-tune FLAN-T5-small.

Teacher: an instruction-following LLM (Qwen2.5-3B-Instruct) with 4 hand-written
examples in the prompt. Its rewrites are FILTERED hard, because the first attempt
(FLAN-T5-large) mostly copied the input, which taught the student to copy:
  - must differ clearly from the source (similarity < 0.65)
  - must keep every number from the source
  - must be easier to read (Flesch +10)
  - sensible length
Hand-written seed pairs (data/simplify_seed.csv) are always included (x5);
the seed 'test' rows are never used for training.

    python scripts/build_simplification_data.py --n 1500
"""
import argparse, difflib, re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SYSTEM = ("You rewrite contract clauses in plain English for ordinary people with no legal training. "
          "Use short sentences and everyday words, and speak to the reader as 'you' where natural. "
          "Keep every obligation, number, date, condition and exception. Never add or drop meaning. "
          "Reply with the rewrite only.")
RELEVANT = ("terminat", "payment", "confiden", "indemn", "liabil", "governing", "assign", "waiver",
            "amend", "sever", "notice", "entire", "survival", "compensation", "fees", "expenses",
            "non-compet", "disclos", "insurance", "renew", "arbitrat", "dispute", "intellectual")


def numbers(t):
    return set(re.findall(r"\d[\d,\.]*\d|\d", t))


def good_pair(src, tgt, flesch):
    sw, tw = len(src.split()), len(tgt.split())
    if not (5 <= tw and 0.25 * sw <= tw <= 1.2 * sw):
        return False
    if difflib.SequenceMatcher(None, src.lower(), tgt.lower()).ratio() >= 0.65:
        return False                       # near-copy
    if not numbers(src) <= numbers(tgt):
        return False                       # lost an amount / date / period
    return flesch(tgt) >= flesch(src) + 10


if __name__ == "__main__":
    import textstat, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--ledgar", default="data/ledgar_train.csv")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    a = ap.parse_args()

    seed = pd.read_csv("data/simplify_seed.csv")
    seed_train, seed_test = seed[seed.split == "train"], seed[seed.split == "test"]
    shots = seed_train.sample(4, random_state=1)

    df = pd.read_csv(a.ledgar)
    df = df[df.text.str.split().str.len().between(15, 60)]
    rel = df[df.label.str.lower().str.contains("|".join(RELEVANT))]
    df = (rel if len(rel) >= a.n else df).sample(min(a.n, len(rel) if len(rel) >= a.n else len(df)), random_state=0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.teacher, padding_side="left")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.float16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.teacher, torch_dtype=torch.float16)
    model = model.to(dev).eval()

    def prompt(clause):
        msgs = [{"role": "system", "content": SYSTEM}]
        for s, t in zip(shots.source, shots.target):
            msgs += [{"role": "user", "content": s}, {"role": "assistant", "content": t}]
        msgs.append({"role": "user", "content": clause})
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    src, outs = df.text.tolist(), []
    for i in range(0, len(src), 16):
        enc = tok([prompt(c) for c in src[i:i + 16]], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=160, do_sample=False, repetition_penalty=1.05,
                               pad_token_id=tok.pad_token_id)
        outs += [o.strip() for o in tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)]
        if (i // 16) % 10 == 0:
            print(i, "/", len(src), flush=True)

    pairs = pd.DataFrame({"source": src, "target": outs})
    ok = [good_pair(s, t, textstat.flesch_reading_ease) for s, t in zip(pairs.source, pairs.target)]
    pairs = pairs[ok]
    print("kept", len(pairs), "of", len(src), "teacher pairs")

    train = pd.concat([pairs, pd.concat([seed_train[["source", "target"]]] * 5)]).sample(frac=1, random_state=0)
    train.to_csv("data/simplify_train.csv", index=False)
    seed_test[["source", "target"]].to_csv("data/simplify_test.csv", index=False)
    print("train", len(train), "| test", len(seed_test))
    print("NOW: read 10-20 rows of data/simplify_train.csv and check the meaning is preserved.")

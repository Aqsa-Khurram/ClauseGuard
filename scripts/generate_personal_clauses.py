"""Generate realistic personal-contract clauses (rental / freelance / job / internship)
with a risk label, using the Qwen teacher, then build risk_train_v2 / risk_val_v2.

    python scripts/generate_personal_clauses.py --k 3
"""
import argparse, re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TYPES = {
    "rental agreement": ["rent amount and due date", "late payment", "security deposit", "lease term and renewal",
                         "rent increase", "eviction and termination", "repairs and maintenance",
                         "guests and subletting", "utilities", "landlord entry to the property", "notice to vacate"],
    "freelance contract": ["payment terms", "revisions", "deadlines and delays", "ownership of the work",
                           "cancellation by the client", "confidentiality", "exclusivity", "scope changes",
                           "liability", "termination"],
    "employment offer": ["salary and bonus", "probation", "notice period", "non-compete", "repaying training costs",
                         "working hours and overtime", "leave", "confidentiality", "termination without cause",
                         "ownership of inventions"],
    "internship agreement": ["stipend", "duration", "confidentiality", "ownership of work", "termination",
                             "working hours"],
}
LEVELS = {
    "low": ("fair and balanced and completely ordinary: it protects both sides and contains NO penalty, "
            "NO indemnity, NO waiver of legal rights and NO termination or change without notice"),
    "medium": ("somewhat one-sided: it carries ONE clear cost, restriction or penalty the signer should check, "
               "but nothing extreme and no waiver of legal rights"),
    "high": ("very one-sided or harmful to the person signing: extreme penalties, giving up legal rights, "
             "ending or changing the deal without notice, unlimited obligations or liability, or large unfair costs"),
}
STYLES = ["formal legal wording", "simple everyday wording"]
SYSTEM = "You write realistic clauses for contracts that ordinary people sign. Reply with the clause only."
BAD = re.compile(r"\b(unfair|one-sided|balanced|risk|risky|harmful|fair)\b", re.I)


def clean(t):
    t = t.strip().split("\n")[0]
    t = re.sub(r'^[\d\.\)\-\s"“]+', "", t).strip(' "”')
    return t


def acceptable(t):
    w = len(t.split())
    return 8 <= w <= 80 and not BAD.search(t) and not t.lower().startswith(("here", "sure", "clause"))


JUDGE_SYS = ("You are a careful reviewer of consumer contracts. Rate how risky the clause is for the ordinary "
             "person who signs it (the tenant, freelancer, employee or intern).\n"
             "low = fair, balanced, ordinary terms with standard protections for both sides.\n"
             "medium = a notable cost, penalty, restriction or one-sided term the signer should check, but common.\n"
             "high = very one-sided or harmful: giving up legal rights, ending or changing the deal without notice, "
             "unlimited obligations or liability (including indemnifying the other side for everything), extreme "
             "penalties, or large unfair costs.\n"
             "Reply with exactly one word: low, medium or high.")


def parse_level(o):
    m = re.search(r"\b(low|medium|high)\b", o.lower())
    return m.group(1) if m else None


def band_verify(df, scores, rule_level):
    """df has intended labels. scores = judge's expected risk in [0, 2].
    Thresholds sit halfway between the median scores of the intended low / medium / high groups.
    Keep a clause only if its score falls in the band of its intended label; 'low' clauses must
    also show no keyword-rule red flags. Clauses in the overlap zones are dropped as ambiguous."""
    d = df.copy()
    d["score"] = scores
    m = d.groupby("label").score.median()
    t1, t2 = (m["low"] + m["medium"]) / 2, (m["medium"] + m["high"]) / 2
    d["rule"] = [rule_level(t) for t in d.text]
    band = d.score.map(lambda x: "low" if x < t1 else "high" if x >= t2 else "medium")
    keep = (band == d.label) & ((d.label != "low") | (d.rule == "low"))
    d["band"] = band
    return d[keep].drop(columns=["score", "rule", "band"]), d, (t1, t2, m)


def build_v2(personal, weak_train, weak_val, weak_n=8000, upweight=4, seed=0):
    val_p = personal.groupby("label", group_keys=False).sample(frac=0.15, random_state=seed)
    train_p = personal.drop(val_p.index)
    wt = weak_train.sample(min(weak_n, len(weak_train)), random_state=seed)
    wv = weak_val.sample(min(1000, len(weak_val)), random_state=seed)
    train = pd.concat([wt[["text", "label"]]] + [train_p[["text", "label"]]] * upweight)
    val = pd.concat([wv[["text", "label"]], val_p[["text", "label"]]])
    return train.sample(frac=1, random_state=seed), val.sample(frac=1, random_state=seed)


if __name__ == "__main__":
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3, help="samples per (type, topic, level, style)")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--skip_generate", action="store_true", help="only re-run the judge on the saved raw clauses")
    a = ap.parse_args()
    from clauseguard import rules

    combos = [] if a.skip_generate else [(c, t, lv, st) for c, ts in TYPES.items() for t in ts for lv in LEVELS for st in STYLES
              for _ in range(a.k)]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.teacher, padding_side="left")
    try:
        model = AutoModelForCausalLM.from_pretrained(a.teacher, dtype=torch.float16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.teacher, torch_dtype=torch.float16)
    model = model.to(dev).eval()
    torch.manual_seed(0)

    def prompt(c):
        ctype, topic, level, style = c
        user = (f"Write ONE clause (1 to 3 sentences) for a {ctype} about: {topic}. "
                f"The clause must be {LEVELS[level]}. Use {style}. Write in the third person (the Tenant, the "
                f"Landlord, the Employee, the Employer, the Freelancer, the Client, the Intern); never use "
                f"'you' or 'we'. Do not add a title or a number, and do not mention fairness or risk.")
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    rows = []
    for i in range(0, len(combos), 24):
        chunk = combos[i:i + 24]
        enc = tok([prompt(c) for c in chunk], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=110, do_sample=True, temperature=0.9, top_p=0.95,
                               pad_token_id=tok.pad_token_id)
        for c, o in zip(chunk, tok.batch_decode(g[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            rows.append({"text": clean(o), "label": c[2], "type": c[0], "topic": c[1]})
        if (i // 24) % 5 == 0:
            print(i, "/", len(combos), flush=True)

    if a.skip_generate:
        raw = Path("data/personal_clauses_raw.csv")
        df = pd.read_csv(raw if raw.exists() else "data/personal_clauses.csv")
    else:
        df = pd.DataFrame(rows)
        df = df[df.text.map(acceptable)].drop_duplicates("text").reset_index(drop=True)
        df.to_csv("data/personal_clauses_raw.csv", index=False)
    print("generated", len(df), "candidate clauses; now judging them ...")

    def judge_msgs(t):
        m = [{"role": "system", "content": JUDGE_SYS}, {"role": "user", "content": f"Clause: {t}\n\nRisk level:"}]
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

    def ids(word):   # token ids for the word with / without capital letter or leading space
        out = set()
        for v in (word, word.capitalize(), " " + word, " " + word.capitalize()):
            e = tok.encode(v, add_special_tokens=False)
            if len(e) >= 1:
                out.add(e[0])
        return sorted(out)
    LOW, MED, HIGH = ids("low"), ids("medium"), ids("high")

    scores = []
    for i in range(0, len(df), 32):
        enc = tok([judge_msgs(t) for t in df.text[i:i + 32]], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            prob = torch.softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
        pl, pm, ph = (prob[:, x].sum(dim=1) for x in (LOW, MED, HIGH))
        tot = (pl + pm + ph).clamp_min(1e-9)
        scores += ((pm + 2 * ph) / tot).tolist()          # expected risk: 0 = low ... 2 = high
    df, table, (t1, t2, med) = band_verify(df, scores, lambda t: rules.risk_score(t)[0])
    print("judge risk score (0=low .. 2=high), median by intended label:", {k: round(v, 2) for k, v in med.items()})
    print("score quartiles by intended label:")
    print(table.groupby("label").score.describe()[["25%", "50%", "75%"]].round(2))
    print(f"thresholds: low < {t1:.2f} <= medium < {t2:.2f} <= high")
    print("score band vs intended label (rows = intended):")
    print(pd.crosstab(table.label, table.band))
    df = df.reset_index(drop=True)
    df.to_csv("data/personal_clauses.csv", index=False)
    print("kept", len(df), "verified clauses", dict(df.label.value_counts()))

    train, val = build_v2(df[["text", "label"]], pd.read_csv("data/risk_train.csv"), pd.read_csv("data/risk_val.csv"))
    train.to_csv("data/risk_train_v2.csv", index=False)
    val.to_csv("data/risk_val_v2.csv", index=False)
    df[df.label == "low"][["text"]].to_csv("data/own_clauses.csv", index=False)   # 'normal' clauses for the autoencoder
    print("risk_train_v2", len(train), "| risk_val_v2", len(val))
    print("NOW: read 15 rows of data/personal_clauses.csv and check the labels make sense.")

"""Keyword rules for clause type + a rough risk score.

This is only a placeholder so the pipeline runs end to end. The BERT
classifier and risk head (weeks 3-4) will replace it, and the rules stay
around as one of our comparison baselines.
"""
import re

CLAUSE_TYPES = {
    "payment": r"\b(pay\w*|fees?|invoice\w*|rents?|salary|deposit\w*|compensation)\b",
    "termination": r"\b(terminat|notice period|cancel|expire|evict)\w*",
    "penalty": r"\b(penalt|fine|liquidated damages|forfeit|bond|deduct)\w*",
    "confidentiality": r"\b(confidential|non-disclosure|nda|proprietary)\w*",
    "liability": r"\b(liable|liability|indemnif|damages)\w*",
    "non_compete": r"\b(non-compete|compete|exclusiv|restrict)\w*",
    "renewal": r"\b(renew|extension|extend)\w*",
    "ip": r"\b(intellectual property|copyright|ownership of work|work product)",
    "revisions": r"\b(revision|unlimited changes)\w*",
}

# (pattern, weight, why)
RISK_SIGNALS = [
    (r"\bunlimited\b", 2, "unlimited obligation"),
    (r"\b(sole|absolute) discretion\b", 2, "one-sided discretion"),
    (r"\bwithout (prior )?notice\b", 2, "no notice required"),
    (r"\b(forfeit|non-refundable|liquidated damages)", 2, "heavy penalty"),
    (r"\bindemnif\w+", 2, "you cover the other side's losses"),
    (r"\b(non-compete|shall not (work|compete))\b", 2, "restricts future work"),
    (r"\b(fine|penalt\w+) of\b", 1, "late fee / fine"),
    (r"\bevict\w*", 1, "eviction"),
    (r"\bbond\b", 1, "service bond"),
    (r"\bautomatically renew\w*", 1, "auto-renewal"),
    (r"\b(waive|waives|waiver)\b", 1, "gives up a right"),
    (r"\bat any time\b", 1, "can change at any time"),
]

# clause-type words win in this order when several match equally
PRIORITY = ["termination", "penalty", "non_compete", "liability", "renewal",
            "confidentiality", "ip", "revisions", "payment"]


def classify_type(text):
    scores = {t: len(re.findall(p, text, re.I)) for t, p in CLAUSE_TYPES.items()}
    best = max(scores.values())
    if best == 0:
        return "other"
    return next(t for t in PRIORITY if scores[t] == best)


def risk_score(text):
    total, reasons = 0, []
    for pat, w, why in RISK_SIGNALS:
        if re.search(pat, text, re.I):
            total += w
            reasons.append(why)
    level = "high" if total >= 3 else "medium" if total >= 1 else "low"
    return level, reasons

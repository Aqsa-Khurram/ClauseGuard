"""Rule-only pipeline (kept as the keyword baseline for evaluation)."""
from .extract import extract_text
from .segment import segment_clauses
from . import rules


def analyse_text(text):
    out = []
    for c in segment_clauses(text):
        level, reasons = rules.risk_score(c["text"])
        out.append({**c, "type": rules.classify_type(c["text"]), "risk": level, "reasons": reasons})
    return out


def analyse_file(path):
    return analyse_text(extract_text(path))

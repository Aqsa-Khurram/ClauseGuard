"""Step 2: split contract text into clauses.

Contracts mostly number their clauses ("1.", "2.1", "Clause 4", "ARTICLE V"),
so we split on those headings first and fall back to paragraphs.
"""
import re

HEADING = re.compile(
    r"^\s*(?:"
    r"(?:clause|article|section)\s+[0-9IVXivx]+[.:)]?"   # Clause 4 / Article V
    r"|\d{1,2}(?:\.\d{1,2})*[.)]\s+"                       # 1.  2.1)  3.2.1.
    r"|\(?[a-z]\)\s+"                                      # (a)  b)
    r")",
    re.IGNORECASE,
)
MIN_WORDS = 6


def clean(text):
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def segment_clauses(text):
    text = clean(text)
    clauses, current = [], []

    def flush():
        joined = " ".join(x.strip() for x in current if x.strip())
        if len(joined.split()) >= MIN_WORDS:
            clauses.append(joined)

    for line in text.split("\n"):
        if HEADING.match(line) and current:
            flush()
            current = [line]
        else:
            current.append(line)
    flush()

    # fallback: if heading detection found almost nothing, split on paragraphs
    if len(clauses) < 3:
        clauses = [p.replace("\n", " ").strip()
                   for p in re.split(r"\n\s*\n", text)
                   if len(p.split()) >= MIN_WORDS]
    return [{"id": i + 1, "text": c} for i, c in enumerate(clauses)]

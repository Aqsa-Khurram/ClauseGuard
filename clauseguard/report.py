"""Pull out key dates / amounts / obligations and build a PDF summary."""
import io
import re
from xml.sax.saxutils import escape

MONEY = re.compile(r"(?:PKR|Rs\.?|USD|\$|€|£)\s?[\d,]+(?:\.\d+)?", re.I)
DATE = re.compile(r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?,?\s*\d{0,4}", re.I)
DURATION = re.compile(r"\b(?:\d+|[a-z]+\s+\(\d+\))\s+(?:business\s+)?(?:day|week|month|year)s?\b", re.I)
OBLIGATION = re.compile(r"\b(shall|must|is required to|are required to|agrees to)\b", re.I)


def key_facts(clauses):
    money, dates, durations, obligations = [], [], [], []
    for c in clauses:
        t = c["text"]
        money += [(m.strip(), c["id"]) for m in MONEY.findall(t)]
        dates += [(m.strip(" ,"), c["id"]) for m in DATE.findall(t)]
        durations += [(m.strip(), c["id"]) for m in DURATION.findall(t)]
        for s in re.split(r"(?<=[.;])\s+", t):
            if OBLIGATION.search(s) and len(s.split()) > 5:
                obligations.append((s.strip(), c["id"]))
    return {"money": money, "dates": dates, "durations": durations, "obligations": obligations[:10]}


def build_pdf(filename, clauses):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    ss = getSampleStyleSheet()
    body = ss["BodyText"]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title="ClauseGuard report")
    story = [Paragraph("ClauseGuard Contract Report", ss["Title"]),
             Paragraph(f"Document: {escape(filename)}", body), Spacer(1, 8)]

    counts = {l: sum(c["risk"] == l for c in clauses) for l in ("high", "medium", "low")}
    story += [Paragraph(f"{len(clauses)} clauses reviewed: <b>{counts['high']} high</b>, "
                        f"{counts['medium']} medium, {counts['low']} low risk.", body), Spacer(1, 8)]

    risky = [c for c in clauses if c["risk"] in ("high", "medium")]
    risky.sort(key=lambda c: c["risk"] != "high")
    story.append(Paragraph("Key risks", ss["Heading2"]))
    if not risky:
        story.append(Paragraph("No medium or high risk clauses were detected.", body))
    for c in risky:
        why = ", ".join(c.get("reasons", [])) or "flagged by the model"
        story.append(Paragraph(f"<b>Clause {c['id']} ({escape(c['type'])}, {c['risk']} risk)</b> - {escape(why)}", body))
        story.append(Paragraph(escape(c.get("plain") or c["text"][:400]), body))
        story.append(Spacer(1, 4))

    facts = key_facts(clauses)
    story.append(Paragraph("Key amounts, dates and periods", ss["Heading2"]))
    rows = [["Item", "Clause"]]
    for k in ("money", "dates", "durations"):
        rows += [[v, str(i)] for v, i in facts[k]]
    if len(rows) == 1:
        rows.append(["None found", "-"])
    tbl = Table(rows, colWidths=[12 * cm, 3 * cm])
    tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                             ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]))
    story += [tbl, Spacer(1, 8), Paragraph("Main obligations", ss["Heading2"])]
    for s, i in facts["obligations"] or [("None detected", "-")]:
        story.append(Paragraph(f"&bull; {escape(s)} (clause {i})", body))

    story += [Spacer(1, 14), Paragraph(
        "<i>ClauseGuard provides general information, not legal advice. "
        "Consult a qualified lawyer before signing anything important.</i>", body)]
    doc.build(story)
    return buf.getvalue()

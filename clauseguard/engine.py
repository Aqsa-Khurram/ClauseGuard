"""Runs every stage. Each model is optional: if it isn't trained/installed yet
the engine falls back to the keyword rules so the app still works."""
from . import rules
from .config import CLAUSE_MODEL_DIR, RISK_MODEL_DIR, ANOMALY_DIR, SIMPLIFIER_DIR
from .segment import segment_clauses


class Engine:
    def __init__(self):
        self._parts = {}
        self.errors = {}

    def _get(self, name, dir_, factory, needs_dir=True):
        if name in self._parts:
            return self._parts[name]
        part = None
        if not needs_dir or dir_.exists():
            try:
                part = factory()
            except Exception as e:           # missing library, bad weights...
                self.errors[name] = f"{type(e).__name__}: {e}"
        self._parts[name] = part
        return part

    @property
    def clause_clf(self):
        from .models import HFClassifier
        return self._get("clause", CLAUSE_MODEL_DIR, lambda: HFClassifier(CLAUSE_MODEL_DIR))

    @property
    def risk_clf(self):
        from .models import HFClassifier
        return self._get("risk", RISK_MODEL_DIR, lambda: HFClassifier(RISK_MODEL_DIR))

    @property
    def anomaly(self):
        from .anomaly import AnomalyDetector
        return self._get("anomaly", ANOMALY_DIR, AnomalyDetector)

    @property
    def simplifier(self):
        from .simplify import Simplifier
        return self._get("simplifier", SIMPLIFIER_DIR, Simplifier, needs_dir=False)

    def status(self):
        return {
            "clause_classifier": "bert" if self.clause_clf else "keyword rules",
            "risk_classifier": "bert" if self.risk_clf else "keyword rules",
            "anomaly_detector": "autoencoder" if self.anomaly else "off",
            "simplifier": ("fine-tuned t5" if getattr(self.simplifier, "tuned", False)
                           else "base t5" if self.simplifier else "off"),
            "errors": self.errors,
        }

    def analyse(self, text, simplify=True, max_simplify=12):
        clauses = segment_clauses(text)
        if not clauses:
            return []
        texts = [c["text"] for c in clauses]

        types = self.clause_clf.predict(texts) if self.clause_clf else None
        risks = self.risk_clf.predict(texts) if self.risk_clf else None
        anom = self.anomaly.score(texts) if self.anomaly else None

        for i, c in enumerate(clauses):
            rule_level, reasons = rules.risk_score(c["text"])
            c["type"], c["type_score"] = types[i] if types else (rules.classify_type(c["text"]), None)
            c["risk"], c["risk_score"] = risks[i] if risks else (rule_level, None)
            order = {"low": 0, "medium": 1, "high": 2}
            if order[rule_level] > order[c["risk"]]:   # hybrid: rules guard against misses
                c["risk"] = rule_level
            c["reasons"] = reasons
            c["anomaly_ratio"], c["unusual"] = anom[i] if anom else (None, False)
            c["plain"] = None

        if simplify and self.simplifier:
            todo = [c for c in clauses if c["risk"] != "low" or c["unusual"]][:max_simplify]
            if todo:
                for c, s in zip(todo, self.simplifier.simplify([c["text"] for c in todo])):
                    c["plain"] = s
        return clauses


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine

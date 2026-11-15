import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("CLAUSEGUARD_MODELS", ROOT / "models"))

CLAUSE_MODEL_DIR = MODELS / "clause_bert"
RISK_MODEL_DIR = MODELS / "risk_bert"
ANOMALY_DIR = MODELS / "anomaly"
SIMPLIFIER_DIR = MODELS / "simplifier"

BASE_CLASSIFIER = "distilbert-base-uncased"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASE_SIMPLIFIER = "google/flan-t5-small"
QA_MODEL = "google/flan-t5-base"
TEACHER_MODEL = "Qwen/Qwen2.5-3B-Instruct"   # only used to build simplification data

RISK_LABELS = ["low", "medium", "high"]
SIMPLIFY_PREFIX = "Rewrite this contract clause in simple everyday English: "

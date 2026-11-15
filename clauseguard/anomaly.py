"""Autoencoder anomaly detector over clause embeddings.

Trained only on 'normal' clauses. A clause it reconstructs badly (high error)
is worded differently from typical contracts and gets flagged for a closer look.
"""
import json
from .config import ANOMALY_DIR
from .embeddings import embed


def build_autoencoder(dim, hidden=128, bottleneck=32):
    import torch.nn as nn
    return nn.Sequential(
        nn.Linear(dim, hidden), nn.ReLU(),
        nn.Linear(hidden, bottleneck), nn.ReLU(),
        nn.Linear(bottleneck, hidden), nn.ReLU(),
        nn.Linear(hidden, dim),
    )


def recon_errors(model, emb):
    import torch
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(emb)
        return ((model(x) - x) ** 2).mean(dim=1).numpy()


class AnomalyDetector:
    def __init__(self, model_dir=ANOMALY_DIR):
        import torch
        meta = json.loads((model_dir / "threshold.json").read_text())
        self.threshold = meta["threshold"]
        self.model = build_autoencoder(meta["dim"])
        self.model.load_state_dict(torch.load(model_dir / "ae.pt", map_location="cpu"))

    def score(self, texts):
        """-> list of (error / threshold, is_unusual). Ratio > 1 means unusual."""
        if not texts:
            return []
        errs = recon_errors(self.model, embed(texts))
        return [(float(e / self.threshold), bool(e > self.threshold)) for e in errs]

"""Train the autoencoder anomaly detector on clause embeddings.

Only 'normal' clauses are used. Optionally add clauses from your own rental /
freelance / job contracts (a CSV with a `text` column) so 'normal' covers them:
  python scripts/train_anomaly.py --train data/ledgar_train.csv --extra data/own_clauses.csv
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clauseguard.anomaly import build_autoencoder, recon_errors
from clauseguard.config import ANOMALY_DIR, EMBED_MODEL
from clauseguard.embeddings import embed

ap = argparse.ArgumentParser()
ap.add_argument("--train", default="data/ledgar_train.csv")
ap.add_argument("--extra", default=None, help="optional CSV with extra normal clauses (text column)")
ap.add_argument("--max", type=int, default=20000)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--out", default=str(ANOMALY_DIR))
a = ap.parse_args()

texts = pd.read_csv(a.train)["text"].dropna().sample(frac=1, random_state=0).tolist()[:a.max]
if a.extra:
    extra = pd.read_csv(a.extra)["text"].dropna().tolist()
    texts += extra * 5                      # upweight our own domain
print("embedding", len(texts), "clauses ...")
emb = embed(texts)
rng = np.random.default_rng(0)
perm = rng.permutation(len(emb)); cut = int(0.9 * len(emb))
tr, va = emb[perm[:cut]], emb[perm[cut:]]

model = build_autoencoder(emb.shape[1])
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
x = torch.from_numpy(tr)
for ep in range(a.epochs):
    model.train()
    idx = torch.randperm(len(x))
    for i in range(0, len(x), 256):
        b = x[idx[i:i + 256]]
        opt.zero_grad(); loss = loss_fn(model(b), b); loss.backward(); opt.step()
    if ep % 5 == 0 or ep == a.epochs - 1:
        print(f"epoch {ep:3d}  val error {recon_errors(model, va).mean():.6f}")

thr = float(np.percentile(recon_errors(model, va), 95))   # 5% of normal clauses flagged
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "ae.pt")
json.dump({"threshold": thr, "dim": int(emb.shape[1]), "embed_model": EMBED_MODEL},
          open(out / "threshold.json", "w"))
print("saved", out, "threshold", thr)

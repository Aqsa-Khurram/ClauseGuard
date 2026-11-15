"""Retrieval-augmented Q&A over one contract.

Retrieve: Sentence-BERT embeddings + FAISS (numpy / TF-IDF fallbacks).
Generate: FLAN-T5, told to answer ONLY from the retrieved clauses.
"""
import numpy as np
from .config import QA_MODEL
from .embeddings import get_embedder


class DocIndex:
    def __init__(self, clauses, embedder="auto"):
        self.clauses = clauses
        texts = [c["text"] for c in clauses]
        self.mode = "tfidf"
        embedder = get_embedder() if embedder == "auto" else embedder
        if embedder is not None:
            self.emb = embedder.encode(texts, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False).astype("float32")
            self.embedder = embedder
            try:
                import faiss
                self.index = faiss.IndexFlatIP(self.emb.shape[1])
                self.index.add(self.emb)
                self.mode = "faiss"
            except ImportError:
                self.mode = "numpy"
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.mat = self.tfidf.fit_transform(texts)

    def search(self, question, k=3):
        k = min(k, len(self.clauses))
        if self.mode == "faiss":
            q = self.embedder.encode([question], normalize_embeddings=True,
                                     convert_to_numpy=True).astype("float32")
            scores, idx = self.index.search(q, k)
            pairs = zip(idx[0], scores[0])
        elif self.mode == "numpy":
            q = self.embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True)[0]
            s = self.emb @ q
            top = np.argsort(-s)[:k]
            pairs = [(i, s[i]) for i in top]
        else:
            s = (self.mat @ self.tfidf.transform([question]).T).toarray().ravel()
            top = np.argsort(-s)[:k]
            pairs = [(i, s[i]) for i in top]
        return [{**self.clauses[int(i)], "score": float(sc)} for i, sc in pairs]


class Answerer:
    def __init__(self, model_name=QA_MODEL):
        self.model_name = model_name
        self.tok = self.model = None
        self.failed = False

    def _load(self):
        if self.model or self.failed:
            return
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tok = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device).eval()
        except Exception:
            self.failed = True

    def answer(self, question, hits):
        self._load()
        if self.model is None:     # extractive fallback keeps the app usable
            top = hits[0]
            return f"Most relevant clause (clause {top['id']}): {top['text']}"
        import torch
        context = "\n".join(f"[Clause {h['id']}] {h['text']}" for h in hits)
        prompt = ("Answer the question using only the contract clauses below. "
                  "If the clauses do not say, answer: Not stated in the contract.\n\n"
                  f"{context}\n\nQuestion: {question}\nAnswer:")
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=768).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=96, num_beams=4)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

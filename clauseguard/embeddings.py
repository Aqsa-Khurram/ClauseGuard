from functools import lru_cache
from .config import EMBED_MODEL


@lru_cache(maxsize=1)
def get_embedder():
    """Sentence-BERT encoder, or None if sentence-transformers isn't installed."""
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(EMBED_MODEL)
    except Exception:
        return None


def embed(texts, embedder=None):
    embedder = embedder or get_embedder()
    if embedder is None:
        raise RuntimeError("sentence-transformers is required for embeddings.")
    return embedder.encode(list(texts), normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype("float32")

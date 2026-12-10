from functools import lru_cache
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_encoder() -> SentenceTransformer:
    """Return a process-wide singleton encoder.

    Both conversation memory and document RAG share one MiniLM instance so the
    model is only loaded into memory once.
    """
    return SentenceTransformer(EMBEDDING_MODEL)

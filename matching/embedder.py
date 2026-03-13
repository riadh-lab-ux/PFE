"""
matching/embedder.py  —  SBERT encoding using all-MiniLM-L6-v2.
Compatible with Python 3.8+
"""

from typing import Optional, List
from sentence_transformers import SentenceTransformer
import numpy as np

# ── Model config ──────────────────────────────────────────────────────────────
MODEL_NAME = "all-MiniLM-L6-v2"

_model: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    """Load (or return cached) SBERT model."""
    global _model
    if _model is None:
        print(f"[INFO] Loading SBERT model: {MODEL_NAME} ...")
        _model = SentenceTransformer(MODEL_NAME)
        print("[INFO] SBERT model loaded.")
    return _model


def encode(text: str) -> List[float]:
    """
    Encode a text string into an embedding vector.
    Returns a list of 384 floats (MiniLM dimensions).
    """
    model     = get_model()
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding.tolist()


def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    Cosine similarity between two normalized embedding vectors.
    Since embeddings are L2-normalized, this is just the dot product.
    Returns a float in [0, 1].
    """
    a = np.array(vec_a)
    b = np.array(vec_b)
    return float(np.dot(a, b))


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t1 = "Senior Python developer with experience in Kubernetes and GCP"
    t2 = "Software engineer skilled in Python, Docker, and cloud infrastructure"
    t3 = "Marketing manager with 10 years in brand strategy"

    e1 = encode(t1)
    e2 = encode(t2)
    e3 = encode(t3)

    print(f"Similarity (Python dev ↔ cloud engineer) : {cosine_similarity(e1, e2):.4f}")
    print(f"Similarity (Python dev ↔ marketing mgr)  : {cosine_similarity(e1, e3):.4f}")
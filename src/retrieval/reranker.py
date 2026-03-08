from sentence_transformers import CrossEncoder
from typing import List

_model = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _model


def rerank(query: str, chunks: List[str], top_k: int = 6) -> List[str]:
    """
    Re-rank chunks against the query using a cross-encoder.
    More accurate than cosine similarity because it scores each
    (query, chunk) pair jointly rather than independently.
    """
    if not chunks:
        return []

    model = _get_model()
    pairs = [(query, chunk) for chunk in chunks]
    scores = model.predict(pairs)

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
    return [chunk for chunk, _ in ranked[:top_k]]

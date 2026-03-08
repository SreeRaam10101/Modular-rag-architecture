from sentence_transformers import SentenceTransformer
from typing import List
import hashlib
import shelve
import os

CACHE_PATH = os.path.join(os.path.dirname(__file__), "../../.embedding_cache")

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True)
    return _model


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def embed_chunks(chunks: List[str]) -> List[List[float]]:
    if not chunks:
        return []

    results: List = [None] * len(chunks)
    to_embed_idx: List[int] = []
    to_embed_texts: List[str] = []

    with shelve.open(CACHE_PATH) as cache:
        for i, chunk in enumerate(chunks):
            key = _hash(chunk)
            if key in cache:
                results[i] = cache[key]
            else:
                to_embed_idx.append(i)
                to_embed_texts.append(chunk)

        if to_embed_texts:
            embeddings = _get_model().encode(
                to_embed_texts,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
            ).tolist()

            for idx, text, embedding in zip(to_embed_idx, to_embed_texts, embeddings):
                cache[_hash(text)] = embedding
                results[idx] = embedding

    return results


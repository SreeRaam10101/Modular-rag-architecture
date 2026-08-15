import hashlib
import os
import shelve
from typing import List

import numpy as np
import requests
from dotenv import load_dotenv

load_dotenv()

CACHE_PATH = os.path.join(os.path.dirname(__file__), "../../.embedding_cache")

NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/embeddings"
NVIDIA_MODEL = "nvidia/nemotron-3-embed-1b"


def _api_key() -> str:
    key = os.environ.get("NVIDIA_API_KEY")
    if not key:
        raise RuntimeError(
            "NVIDIA_API_KEY environment variable is not set. "
            "Get a free key at https://build.nvidia.com/nvidia/nemotron-3-embed-1b"
        )
    return key


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _embed_batch(texts: List[str], input_type: str) -> List[List[float]]:
    response = requests.post(
        NVIDIA_API_URL,
        headers={
            "Authorization": f"Bearer {_api_key()}",
            "Accept": "application/json",
        },
        json={
            "input": texts,
            "model": NVIDIA_MODEL,
            "input_type": input_type,
            "truncate": "END",
        },
        timeout=60,
    )
    response.raise_for_status()
    embeddings = [item["embedding"] for item in response.json()["data"]]

    # API normalization isn't guaranteed — vector_store.py relies on
    # unit-length vectors for its cosine-similarity-via-dot-product search.
    return [(np.array(e) / np.linalg.norm(e)).tolist() for e in embeddings]


def _embed(texts: List[str], input_type: str) -> List[List[float]]:
    if not texts:
        return []

    results: List = [None] * len(texts)
    to_embed_idx: List[int] = []
    to_embed_texts: List[str] = []
    prefix = f"{input_type}:"

    with shelve.open(CACHE_PATH) as cache:
        for i, text in enumerate(texts):
            key = prefix + _hash(text)
            if key in cache:
                results[i] = cache[key]
            else:
                to_embed_idx.append(i)
                to_embed_texts.append(text)

        if to_embed_texts:
            embeddings = _embed_batch(to_embed_texts, input_type)
            for idx, text, embedding in zip(to_embed_idx, to_embed_texts, embeddings):
                cache[prefix + _hash(text)] = embedding
                results[idx] = embedding

    return results


def embed_chunks(chunks: List[str]) -> List[List[float]]:
    return _embed(chunks, input_type="passage")


def embed_query(text: str) -> List[float]:
    return _embed([text], input_type="query")[0]

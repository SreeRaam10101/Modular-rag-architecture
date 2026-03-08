import faiss
import numpy as np
import json
import os
from typing import List, Tuple, Dict, Optional


class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.texts: List[str] = []
        self.metadata: List[Dict] = []

    def add(
        self,
        vectors: List[List[float]],
        texts: List[str],
        metadata: Optional[List[Dict]] = None
    ) -> None:
        if not vectors or not texts:
            return

        assert len(vectors) == len(texts), "Vectors and texts must align"

        vectors_np = np.array(vectors).astype("float32")
        # Vectors are already L2-normalized by embed_chunks (normalize_embeddings=True)
        # Do NOT normalize again — double normalization distorts similarity scores
        self.index.add(vectors_np)
        self.texts.extend(texts)
        self.metadata.extend(metadata or [{} for _ in texts])

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5
    ) -> List[Tuple[str, float, Dict]]:
        """
        Search for the top_k most similar chunks.
        Returns (text, score, metadata) tuples.
        """
        query_np = np.array([query_vector]).astype("float32")

        scores, indices = self.index.search(query_np, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            results.append((self.texts[idx], float(score), self.metadata[idx]))

        return results

    def save(self, path: str) -> None:
        """Persist the index and text store to disk."""
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "store.json"), "w") as f:
            json.dump({"dim": self.dim, "texts": self.texts, "metadata": self.metadata}, f)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        """Load a previously saved VectorStore from disk."""
        with open(os.path.join(path, "store.json")) as f:
            data = json.load(f)
        store = cls(dim=data["dim"])
        store.index = faiss.read_index(os.path.join(path, "index.faiss"))
        store.texts = data["texts"]
        store.metadata = data.get("metadata", [{} for _ in store.texts])
        return store

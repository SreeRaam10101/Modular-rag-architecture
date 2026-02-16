import faiss
import numpy as np
from typing import List, Tuple


class VectorStore:
    def __init__(self, dim: int):
        """
        dim: embedding dimensionality (e.g., 384)
        """
        self.dim = dim

        # Flat index with cosine similarity
        self.index = faiss.IndexFlatIP(dim)

        self.texts: List[str] = []

    def add(self, vectors: List[List[float]], texts: List[str]) -> None:
        """
        Add vectors and their corresponding text chunks to the index.
        """
        if not vectors or not texts:
            return

        assert len(vectors) == len(texts), "Vectors and texts must align"

        vectors_np = np.array(vectors).astype("float32")
        faiss.normalize_L2(vectors_np)

        self.index.add(vectors_np)
        self.texts.extend(texts)

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Search for the top_k most similar chunks.
        Returns (text, score) tuples.
        """
        query_np = np.array([query_vector]).astype("float32")
        faiss.normalize_L2(query_np)

        scores, indices = self.index.search(query_np, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:
                continue
            results.append((self.texts[idx], float(score)))

        return results

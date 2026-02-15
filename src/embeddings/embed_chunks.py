from sentence_transformers import SentenceTransformer
from typing import List
#from src.preprocessing.chunk_text import chunk_text

# Load once at import time
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2") # Load the miniLLM model from hugging face transformers

def embed_chunks(chunks: List[str]) -> List[List[float]]:
    if not chunks:
        return []
    embeddings = model.encode(
        chunks,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.tolist()


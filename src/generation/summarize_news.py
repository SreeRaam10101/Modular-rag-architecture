"""
RAG-based news summarization.

Implements a two-stage summarization pipeline:
1. Chunk-level compression
2. Long-form synthesis
"""

from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import ollama

from src.embeddings.embed_chunks import embed_chunks, embed_query
from src.retrieval.vector_store import VectorStore
from src.retrieval.keyword_filter import keyword_filter
from src.retrieval.bm25_store import BM25Store
from src.retrieval.reranker import rerank


OLLAMA_MODEL = "llama3.2:3b"


# ---------------------------
# Stage 1 – Chunk Summaries
# ---------------------------

_ERROR_PHRASES = [
    "i don't see any news content",
    "please provide",
    "no news content",
    "can you please provide",
    "i'd like you to provide",
]


def _is_bad_summary(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in _ERROR_PHRASES)


def _summarize_one(chunk: str) -> str:
    if len(chunk.strip()) < 150:
        return ""

    prompt = (
        "Summarize the following news content in 2-3 sentences. "
        "Do not add information not present in the text.\n\n"
        f"Content:\n{chunk}\n\nSummary:"
    )

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    summary = response["message"]["content"].strip()

    if _is_bad_summary(summary):
        print("Skipping bad summary (model confusion on short chunk)")
        return ""

    print("Chunk summary:", summary[:100])
    return summary


def summarize_chunks(chunks: List[str], max_workers: int = 3) -> List[str]:
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_summarize_one, c): i for i, c in enumerate(chunks)}
        results = [""] * len(chunks)
        for fut in as_completed(futures):
            results[futures[fut]] = fut.result()

    return [s for s in results if s]


# ---------------------------
# Stage 2 – Final Synthesis
# ---------------------------

def synthesize_news_summary(topic: str, chunk_summaries: List[str]) -> str:

    if not chunk_summaries:
        return "No relevant news found for this topic."

    context = "\n".join(chunk_summaries)

    prompt = (
        f"Topic: {topic}\n\n"
        f"News Highlights:\n{context}\n\n"
        "Write a concise industry briefing (approximately 1 minute read). "
        "Summarize the main developments across companies and markets. "
        "Be factual, avoid repetition, do not invent information.\n\nBriefing:"
    )

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"].strip()


# ---------------------------
# Main RAG Pipeline
# ---------------------------

def summarize_news(
    topic: str,
    all_chunks: List[str],
    top_k: int = 15
) -> Tuple[str, List[str]]:

    if not all_chunks:
        return "No news content available.", []

    print("\nTOPIC:", topic)

    # -----------------------------
    # Keyword Pre-filter
    # -----------------------------
    filtered_chunks = keyword_filter(all_chunks, topic)
    working_chunks = filtered_chunks if filtered_chunks else all_chunks

    # -----------------------------
    #  BM25 Lexical Retrieval
    # -----------------------------
    bm25_store = BM25Store(working_chunks)
    bm25_results = bm25_store.search(topic, top_k=top_k)

    if not bm25_results:
        return "No relevant lexical matches found.", []

    bm25_chunks = [text for text, _ in bm25_results]

    print("BM25 shortlisted:", len(bm25_chunks))

    # -----------------------------
    # Dense Re-ranking (FAISS)
    # -----------------------------
    vectors = embed_chunks(bm25_chunks)

    store = VectorStore(dim=len(vectors[0]))
    store.add(vectors, bm25_chunks)

    query_vector = embed_query(topic)
    results = store.search(query_vector, top_k=8)

    SIM_THRESHOLD = 0.30

    # Filter by similarity — results are (text, score, metadata) after vector_store update
    filtered = [
        (text, score)
        for text, score, _meta in results
        if score >= SIM_THRESHOLD
    ]

    filtered = sorted(filtered, key=lambda x: x[1], reverse=True)
    retrieved_chunks = [text for text, _ in filtered]

    if not retrieved_chunks:
        print("Dense similarity weak — falling back to top FAISS results")
        retrieved_chunks = [text for text, _score, _meta in results[:4]]

    # -----------------------------
    # Cross-encoder Re-ranking
    # -----------------------------
    retrieved_chunks = rerank(topic, retrieved_chunks, top_k=6)
    print("After reranking:", len(retrieved_chunks))

    for text in retrieved_chunks:
        print("\nRETRIEVED:\n", text[:200])

    # -----------------------------
    # Stage 1 – Chunk Summaries
    # -----------------------------
    chunk_summaries = summarize_chunks(retrieved_chunks)

    # -----------------------------
    # Stage 2 – Final Synthesis
    # -----------------------------
    summary = synthesize_news_summary(topic, chunk_summaries)
    return summary, retrieved_chunks
"""
RAG-based news summarization.

Implements a two-stage summarization pipeline:
1. Chunk-level compression
2. Long-form synthesis
"""

import re
from typing import List
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.embeddings.embed_chunks import embed_chunks
from src.retrieval.vector_store import VectorStore
from src.retrieval.keyword_filter import keyword_filter
from src.retrieval.bm25_store import BM25Store




# ---------------------------
# Model Loading
# ---------------------------

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")

# ---------------------------
# Stage 1 – Chunk Summaries
# ---------------------------

def summarize_chunks(chunks: List[str], max_length: int = 120) -> List[str]:
    summaries: List[str] = []

    for chunk in chunks:
        prompt = (
            "Summarize the following news content in 2–3 sentences. "
            "Do not add information that is not present.\n\n"
            f"Content:\n{chunk}\n\n"
            "Summary:"
        )

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        outputs = model.generate(
            **inputs,
            max_length=max_length,
            do_sample=False
        )

        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        summaries.append(summary.strip())

        print("Chunk summary:", summary)

    return summaries


# ---------------------------
# Stage 2 – Final Synthesis
# ---------------------------

def synthesize_news_summary(
    topic: str,
    chunk_summaries: List[str],
    max_length: int = 400
) -> str:

    if not chunk_summaries:
        return "No relevant news found for this topic."

    context = "\n".join(chunk_summaries)

    prompt = (
        f"Topic: {topic}\n\n"
        f"News Highlights:\n{context}\n\n"
        "Write a concise industry briefing (approximately 1 minute read). "
        "Summarize the main developments across companies and markets. "
        "Be factual and avoid repetition. "
        "Do not invent information.\n\n"
        "Briefing:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        min_new_tokens=180,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


# ---------------------------
# Main RAG Pipeline
# ---------------------------

def summarize_news(
    topic: str,
    all_chunks: List[str],
    top_k: int = 15
) -> str:

    if not all_chunks:
        return "No news content available."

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
        return "No relevant lexical matches found."

    bm25_chunks = [text for text, _ in bm25_results]

    print("BM25 shortlisted:", len(bm25_chunks))

    # -----------------------------
    # Dense Re-ranking (FAISS)
    # -----------------------------
    vectors = embed_chunks(bm25_chunks)

    store = VectorStore(dim=len(vectors[0]))
    store.add(vectors, bm25_chunks)

    query_vector = embed_chunks([topic])[0]
    results = store.search(query_vector, top_k=8)

    SIM_THRESHOLD = 0.30

    # Filter by similarity
    filtered = [
        (text, score)
        for text, score in results
        if score >= SIM_THRESHOLD
    ]

    # Sort descending
    filtered = sorted(filtered, key=lambda x: x[1], reverse=True)

    retrieved_chunks = [text for text, _ in filtered]

    # Fallback if semantic scores are weak
    if not retrieved_chunks:
        print("⚠️ Dense similarity weak — falling back to top FAISS results")
        retrieved_chunks = [text for text, _ in results[:4]]

    print("Retrieved chunks:", len(retrieved_chunks))

    for text in retrieved_chunks:
        print("\nRETRIEVED:\n", text[:200])

    # -----------------------------
    # Stage 1 – Chunk Summaries
    # -----------------------------
    chunk_summaries = summarize_chunks(retrieved_chunks)

    # -----------------------------
    # Stage 2 – Final Synthesis
    # -----------------------------
    return synthesize_news_summary(topic, chunk_summaries)
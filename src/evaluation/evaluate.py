"""
Lightweight RAG evaluation metrics — no external dependencies.

context_relevance : how much of the query is covered by retrieved chunks
answer_faithfulness: how much of the answer is grounded in retrieved chunks
"""

import re
from typing import List, Dict

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "is", "was", "are", "were", "be", "been",
    "have", "has", "had", "it", "its", "that", "this", "by", "from",
}


def _tokenize(text: str) -> set:
    return set(re.findall(r"\w+", text.lower()))


def context_relevance(query: str, chunks: List[str]) -> float:
    """Fraction of query terms found anywhere in the retrieved context."""
    query_terms = _tokenize(query) - _STOPWORDS
    if not query_terms:
        return 0.0
    context_terms = _tokenize(" ".join(chunks))
    return round(len(query_terms & context_terms) / len(query_terms), 3)


def answer_faithfulness(answer: str, chunks: List[str]) -> float:
    """Fraction of non-trivial answer words that appear in the retrieved context."""
    answer_terms = _tokenize(answer) - _STOPWORDS
    if not answer_terms:
        return 0.0
    context_terms = _tokenize(" ".join(chunks))
    return round(len(answer_terms & context_terms) / len(answer_terms), 3)


def evaluate(
    query: str,
    retrieved_chunks: List[str],
    answer: str
) -> Dict[str, float]:
    return {
        "context_relevance": context_relevance(query, retrieved_chunks),
        "answer_faithfulness": answer_faithfulness(answer, retrieved_chunks),
        "chunks_retrieved": len(retrieved_chunks),
    }


"""
RAG-based news summarization.

Implements a two-stage summarization pipeline:
1. Chunk-level compression
2. Long-form synthesis
"""


from typing import List
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-large")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large")


def summarize_chunks(chunks: List[str], max_length: int = 120) -> List[str]:
    """
    Summarize each news chunk into a short, factual summary.
    """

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

    return summaries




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
    max_new_tokens=350,
    min_new_tokens=180,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.15,
    no_repeat_ngram_size=3
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()




from src.embeddings.embed_chunks import embed_chunks
from src.retrieval.vector_store import VectorStore



def summarize_news(
    topic: str,
    all_chunks: List[str],
    top_k: int = 20
) -> str:

    if not all_chunks:
        return "No news content available."

    # Embed and index
    vectors = embed_chunks(all_chunks)
    store = VectorStore(dim=len(vectors[0]))
    store.add(vectors, all_chunks)

    # Retrieve
    retrieval_query = (
    "AI chip manufacturing semiconductor competition "
    "Intel AMD Nvidia GPU CPU data center AI accelerators "
    "market share fabrication TSMC process nodes antitrust"
)

    query_vector = embed_chunks([retrieval_query])[0]
    results = store.search(query_vector, top_k=top_k)

    # Debug similarity scores
    for text, score in results[:10]:
        print("Similarity:", score)

    # Apply stricter threshold
    retrieved_chunks = [
        text for text, score in results
        if score > 0.45
    ][:6]

    # Fallback if nothing strong
    if not retrieved_chunks:
        retrieved_chunks = [text for text, _ in results[:4]]

    print("Retrieved chunks:", len(retrieved_chunks))
    # fallback if nothing strong
    if not retrieved_chunks:
        retrieved_chunks = [text for text, _ in results[:6]]

    print("Retrieved chunks:", len(retrieved_chunks))   

    # Stage 1
    chunk_summaries = summarize_chunks(retrieved_chunks)

    # Stage 2
    return synthesize_news_summary(topic, chunk_summaries)
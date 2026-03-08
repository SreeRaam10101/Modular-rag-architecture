import ollama
from typing import List

OLLAMA_MODEL = "llama3.2:3b"


def generate_answer(
    query: str,
    retrieved_chunks: List[str],
    max_length: int = 1024
) -> str:
    """
    Generate an answer grounded in retrieved context using a local Ollama model.
    """

    if not retrieved_chunks:
        return "I could not find relevant information."

    context = "\n".join(retrieved_chunks)

    prompt = (
        "Answer the question using ONLY the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\nAnswer:"
    )

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"].strip()

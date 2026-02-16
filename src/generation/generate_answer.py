from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from typing import List

# Load once
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")


def generate_answer(
    query: str,
    retrieved_chunks: List[str],
    max_length: int = 1024
) -> str:
    """
    Generate an answer grounded in retrieved context.
    """

    if not retrieved_chunks:
        return "I could not find relevant information."

    context = "\n".join(retrieved_chunks)

    prompt = (
        "Answer the question using ONLY the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    outputs = model.generate(
        **inputs,
        max_length=max_length,
        do_sample=False
    )

    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return answer.strip()

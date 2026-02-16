
#Split text into sentence-aware overlapping chunks.
#Parameters
#text : str - Cleaned input text ; 
#chunk_size : int - Approximate maximum number of characters per chunk 
#overlap_sentences : int Number of sentences to overlap between consecutive chunks
#Returns:  List[str] ; List of text chunks


import nltk
from typing import List

# Ensure punkt exists
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")


def chunk_text(
    text: str,
    chunk_size: int = 350,
    overlap_sentences: int = 1
) -> List[str]:

    if not text:
        return []

    sentences = nltk.sent_tokenize(text)

    chunks: List[str] = []
    current_sentences: List[str] = []
    current_length = 0

    for sentence in sentences:
        sentence_length = len(sentence)

        if current_length + sentence_length <= chunk_size:
            current_sentences.append(sentence)
            current_length += sentence_length
        else:
            chunk = " ".join(current_sentences).strip()
            if chunk:
                chunks.append(chunk)

            # Apply overlap
            current_sentences = (
                current_sentences[-overlap_sentences:]
                if overlap_sentences > 0
                else []
            )

            current_length = sum(len(s) for s in current_sentences)

            current_sentences.append(sentence)
            current_length += sentence_length

    if current_sentences:
        chunk = " ".join(current_sentences).strip()
        if chunk:
            chunks.append(chunk)

    return chunks
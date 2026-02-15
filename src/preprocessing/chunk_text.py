
#Split text into sentence-aware overlapping chunks.
#Parameters
#text : str - Cleaned input text ; 
#chunk_size : int - Approximate maximum number of characters per chunk 
#overlap_sentences : int Number of sentences to overlap between consecutive chunks
#Returns:  List[str] ; List of text chunks


import nltk
from typing import List

def chunk_text(
        text: str,
        chunk_size: int= 500,
        overlap_sentences: int=  2
)-> List[str]:
    if not text:
        return []
    
    sentances = nltk.sent_tokenize(text)
    chunks: List[str] = []
    current_sentances: List[str] = []
    current_length = 0

    for sentance in sentances:
        sentance_length = len(sentance)
        if current_length + sentance_length <= chunk_size:
            current_sentances.append(sentance)
            current_length += sentance_length
        else:
            chunk = " ".join(current_sentances).strip()
            if chunk:
                chunks.append(chunk)
            current_sentances = (
                current_sentances[-overlap_sentences:]
                if overlap_sentences >0
                else []
            )
            current_length = sum(len(s) for s in current_sentances)

            current_sentances.append(sentance)
            current_length += sentance_length
            
    if current_sentances:
        chunk = " ".join(current_sentances).strip()
        if chunk:
            chunks.append(chunk)
    return chunks
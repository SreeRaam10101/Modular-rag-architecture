import re
from typing import List


def keyword_filter(chunks: List[str], topic: str) -> List[str]:
    topic_words = re.findall(r"\w+", topic.lower())
    topic_words = [w for w in topic_words if len(w) > 4]

    filtered = []
    for chunk in chunks:
        chunk_lower = chunk.lower()

        matches = sum(1 for word in topic_words if word in chunk_lower)

        if matches >= 2:
            filtered.append(chunk)

    return filtered
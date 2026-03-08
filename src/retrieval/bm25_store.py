from rank_bm25 import BM25Okapi
import re

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "is", "was", "are", "were", "be", "been",
    "have", "has", "had", "it", "its", "that", "this", "by", "from",
    "not", "no", "do", "does", "did", "will", "would", "could", "should",
    "can", "may", "might", "shall", "about", "into", "through", "during",
    "before", "after", "above", "below", "between", "under", "over",
    "then", "than", "so", "if", "when", "where", "how", "what", "which",
    "who", "whom", "why", "all", "each", "every", "both", "few", "more",
    "most", "other", "some", "such", "only", "own", "same", "also",
    "just", "very", "too", "any", "here", "there", "up", "out",
}


class BM25Store:
    def __init__(self, documents):
        self.documents = documents
        self.tokenized_docs = [self.tokenize(doc) for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)

    def tokenize(self, text):
        tokens = re.findall(r"\w+", text.lower())
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]

    def search(self, query, top_k=10):
        tokenized_query = self.tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        ranked = sorted(
            zip(self.documents, scores),
            key=lambda x: x[1],
            reverse=True
        )
        return ranked[:top_k]
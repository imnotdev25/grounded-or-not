"""Dependency-free lexical evidence ranking over a document's passages."""

from collections import Counter
from math import log, sqrt
import re
from typing import Literal


Method = Literal["tfidf", "bm25"]
METHODS: tuple[Method, ...] = ("tfidf", "bm25")


def terms(text: str) -> Counter[str]:
    return Counter(re.findall(r"[^\W_]+(?:[.'’][^\W_]+)*", text.casefold()))


class PassageIndex:
    def __init__(self, passages: list[str]):
        self.passages = tuple(passages)
        self.counts = [terms(passage) for passage in passages]
        self.lengths = [sum(counts.values()) for counts in self.counts]
        size = len(passages)
        self.average_length = (sum(self.lengths) / size or 1) if size else 1
        frequency = Counter(term for counts in self.counts for term in counts)
        self.idf = {term: 1 + log((size + 1) / (df + 1)) for term, df in frequency.items()}
        self.bm25_idf = {term: log(1 + (size - df + 0.5) / (df + 0.5))
                         for term, df in frequency.items()}
        self.norms = [
            sqrt(sum((count * self.idf[term]) ** 2 for term, count in counts.items()))
            for counts in self.counts
        ]

    def rank(self, claim: str, method: Method, limit: int = 3) -> list[tuple[int, float]]:
        """Return positive-scoring (zero-based passage index, score) pairs."""
        if method not in METHODS or limit < 1:
            raise ValueError("Expected tfidf or bm25 and a positive limit")
        query = {term: count for term, count in terms(claim).items() if term in self.idf}
        query_norm = sqrt(sum((count * self.idf[term]) ** 2 for term, count in query.items()))
        ranked = []
        for index, counts in enumerate(self.counts):
            shared = query.keys() & counts.keys()
            if not shared:
                continue
            if method == "tfidf":
                score = sum(query[term] * counts[term] * self.idf[term] ** 2
                            for term in sorted(shared)) / (query_norm * self.norms[index])
            else:
                k1, b = 1.2, 0.75
                length_factor = k1 * (1 - b + b * self.lengths[index] / self.average_length)
                score = sum(self.bm25_idf[term] * counts[term] * (k1 + 1)
                            / (counts[term] + length_factor) for term in sorted(shared))
            ranked.append((index, score))
        return sorted(ranked, key=lambda hit: (-hit[1], hit[0]))[:limit]

"""Local deterministic retrievers. No network, no randomness, no external libraries."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass

from .corpus import Document
from .text import tokenize


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float


class Retriever(ABC):
    """Indexes documents and ranks them. Subclasses decide which tokens are indexed."""

    name = "base"

    def __init__(self, docs: list[Document]) -> None:
        if not docs:
            raise ValueError("cannot index an empty corpus")
        ids = [d.id for d in docs]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate document ids")
        self.docs = docs
        self.tokens: dict[str, list[str]] = {d.id: self.index_tokens(d) for d in docs}
        self._build()

    def index_tokens(self, doc: Document) -> list[str]:
        return tokenize(doc.text)

    @abstractmethod
    def _build(self) -> None: ...

    @abstractmethod
    def _score(self, query_tokens: list[str], doc_id: str) -> float: ...

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = tokenize(query)
        if not q:
            return []
        hits = [Hit(d.id, self._score(q, d.id)) for d in self.docs]
        hits = [h for h in hits if h.score > 0]
        # Ties are broken by document id so results are stable.
        hits.sort(key=lambda h: (-h.score, h.doc_id))
        return hits[:k]

    def coverage(self, query: str, doc_id: str) -> float:
        """Share of distinct query terms present in the indexed tokens of a document."""
        q = set(tokenize(query))
        if not q:
            return 0.0
        return len(q & set(self.tokens[doc_id])) / len(q)


class BM25(Retriever):
    name = "bm25"

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        super().__init__(docs)

    def _build(self) -> None:
        self.tf = {i: Counter(t) for i, t in self.tokens.items()}
        self.len = {i: len(t) for i, t in self.tokens.items()}
        self.avg_len = sum(self.len.values()) / len(self.len) or 1.0
        df: Counter[str] = Counter()
        for counts in self.tf.values():
            df.update(counts.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _score(self, query_tokens: list[str], doc_id: str) -> float:
        tf = self.tf[doc_id]
        norm = self.k1 * (1 - self.b + self.b * self.len[doc_id] / self.avg_len)
        score = 0.0
        for t in set(query_tokens):
            f = tf.get(t, 0)
            if f:
                score += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return score


class TfIdf(Retriever):
    name = "tfidf"

    def _build(self) -> None:
        n = len(self.docs)
        df: Counter[str] = Counter()
        for toks in self.tokens.values():
            df.update(set(toks))
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.vec: dict[str, dict[str, float]] = {}
        for i, toks in self.tokens.items():
            raw = {t: (1 + math.log(c)) * self.idf[t] for t, c in Counter(toks).items()}
            norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
            self.vec[i] = {t: v / norm for t, v in raw.items()}

    def _score(self, query_tokens: list[str], doc_id: str) -> float:
        vec = self.vec[doc_id]
        return sum(vec.get(t, 0.0) * self.idf.get(t, 0.0) for t in set(query_tokens))


class HeadOnly(BM25):
    """Deliberately weak engine for the demo: indexes only the first tokens of each document.

    It stands in for a real-world regression such as a chunker that truncates documents.
    """

    name = "head_only"
    HEAD_TOKENS = 12

    def index_tokens(self, doc: Document) -> list[str]:
        return tokenize(doc.text)[: self.HEAD_TOKENS]


ENGINES: dict[str, type[Retriever]] = {
    BM25.name: BM25,
    TfIdf.name: TfIdf,
    HeadOnly.name: HeadOnly,
}


def build_engine(name: str, docs: list[Document]) -> Retriever:
    try:
        cls = ENGINES[name]
    except KeyError:
        raise ValueError(
            f"unknown engine '{name}'. Available: {', '.join(sorted(ENGINES))}"
        ) from None
    return cls(docs)

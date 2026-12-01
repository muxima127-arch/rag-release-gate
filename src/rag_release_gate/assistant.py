"""A deterministic extractive assistant: retrieve, decide whether to abstain, cite."""

from __future__ import annotations

from dataclasses import dataclass, field

from .retrievers import Hit, Retriever
from .text import sentences, tokenize

IDK = "I do not know based on the available documents."


@dataclass(frozen=True)
class AssistantConfig:
    k: int = 3
    # The top document must contain at least this share of the query terms, or we abstain.
    min_coverage: float = 0.6
    # Extra documents in the top-k are cited when they cover at least this share of the terms.
    cite_coverage: float = 0.3
    max_citations: int = 2


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[str]
    abstained: bool
    hits: list[Hit] = field(default_factory=list)


def _best_sentence(question: str, doc_text: str) -> str:
    q = set(tokenize(question))
    best = ""
    best_overlap = -1
    for s in sentences(doc_text):
        overlap = len(q & set(tokenize(s)))
        if overlap > best_overlap:
            best, best_overlap = s, overlap
    return best


class Assistant:
    def __init__(self, retriever: Retriever, config: AssistantConfig | None = None) -> None:
        self.retriever = retriever
        self.config = config or AssistantConfig()
        self._text = {d.id: d.text for d in retriever.docs}

    def ask(self, question: str) -> Answer:
        cfg = self.config
        hits = self.retriever.search(question, cfg.k)
        if not hits or self.retriever.coverage(question, hits[0].doc_id) < cfg.min_coverage:
            return Answer(IDK, [], True, hits)
        cited = [hits[0].doc_id]
        for h in hits[1:]:
            if len(cited) >= cfg.max_citations:
                break
            if self.retriever.coverage(question, h.doc_id) >= cfg.cite_coverage:
                cited.append(h.doc_id)
        body = " ".join(_best_sentence(question, self._text[c]) for c in cited)
        return Answer(f"{body} " + " ".join(f"[{c}]" for c in cited), cited, False, hits)

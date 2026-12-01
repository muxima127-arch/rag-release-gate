"""Tokenization shared by every retriever, so engines differ only in ranking."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an and are as at be by can do does for from has have how i if in is it its
    my of on or our so that the their there this to was we what when which who will
    with you your me not any""".split()
)

_WORD = re.compile(r"[a-z0-9]+")


def stem(token: str) -> str:
    """Very light suffix stripping. Deterministic and good enough for plural forms."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    tokens = _WORD.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_SPLIT.split(text.replace("\n", " "))]
    return [p for p in parts if p]

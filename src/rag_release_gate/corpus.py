"""Document loading. A document id is the file name without extension."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def load_corpus(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise FileNotFoundError(f"documents directory not found: {directory}")
    docs = [
        Document(id=p.stem, text=p.read_text(encoding="utf-8"))
        for p in sorted(directory.glob("*.md"))
    ]
    if not docs:
        raise ValueError(f"no .md documents in {directory}")
    return docs

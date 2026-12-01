from pathlib import Path

import pytest

from rag_release_gate.corpus import Document

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"


@pytest.fixture
def docs() -> list[Document]:
    return [
        Document("cats", "Cats sleep a lot. A cat sleeps about 15 hours a day. Cats purr."),
        Document("dogs", "Dogs need daily walks. A dog eats twice a day. Dogs bark."),
        Document("birds", "Birds can fly. Parrots can copy human speech. Birds lay eggs."),
    ]

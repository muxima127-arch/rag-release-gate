import math

import pytest

from rag_release_gate.corpus import Document, load_corpus
from rag_release_gate.retrievers import BM25, ENGINES, HeadOnly, TfIdf, build_engine
from rag_release_gate.text import sentences, stem, tokenize

from .conftest import DEMO


def test_tokenize_lowercases_drops_stopwords_and_stems():
    assert tokenize("The Cats are SLEEPING, and dogs bark!") == ["cat", "sleeping", "dog", "bark"]


def test_stem_keeps_short_and_double_s_words():
    assert stem("bus") == "bus"
    assert stem("glass") == "glass"
    assert stem("policies") == "policy"


def test_sentences_split():
    assert sentences("One. Two!  Three?") == ["One.", "Two!", "Three?"]


@pytest.mark.parametrize("engine", ["bm25", "tfidf"])
def test_ranks_the_matching_document_first(docs, engine):
    r = build_engine(engine, docs)
    assert r.search("how many hours does a cat sleep")[0].doc_id == "cats"
    assert r.search("parrot speech")[0].doc_id == "birds"


def test_bm25_idf_matches_hand_computation(docs):
    r = BM25(docs)
    # "cat" appears in 1 of 3 documents: idf = ln(1 + (3 - 1 + 0.5) / (1 + 0.5))
    assert math.isclose(r.idf["cat"], math.log(1 + 2.5 / 1.5))


def test_no_match_returns_nothing(docs):
    assert build_engine("bm25", docs).search("submarine engine") == []


def test_empty_query_and_stopword_only_query_return_nothing(docs):
    r = build_engine("bm25", docs)
    assert r.search("") == []
    assert r.search("the and of") == []


def test_ties_are_broken_by_document_id():
    d = [Document("b", "alpha beta"), Document("a", "alpha beta")]
    hits = BM25(d).search("alpha")
    assert [h.doc_id for h in hits] == ["a", "b"]


def test_k_limits_results(docs):
    assert len(build_engine("tfidf", docs).search("cats dogs birds", k=2)) == 2


def test_empty_corpus_and_duplicate_ids_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        BM25([])
    with pytest.raises(ValueError, match="duplicate"):
        TfIdf([Document("x", "a"), Document("x", "b")])


def test_unknown_engine(docs):
    with pytest.raises(ValueError, match="unknown engine"):
        build_engine("nope", docs)


def test_head_only_ignores_text_after_the_head():
    text = " ".join(["filler"] * HeadOnly.HEAD_TOKENS) + " secret"
    docs = [Document("d", text), Document("e", "other words here")]
    assert BM25(docs).search("secret")[0].doc_id == "d"
    assert HeadOnly(docs).search("secret") == []


def test_coverage_is_share_of_query_terms_in_document(docs):
    r = build_engine("bm25", docs)
    assert r.coverage("cats purr loudly", "cats") == pytest.approx(2 / 3)
    assert r.coverage("", "cats") == 0.0


def test_retrieval_is_deterministic(docs):
    a = build_engine("bm25", docs).search("dogs and cats")
    b = build_engine("bm25", docs).search("dogs and cats")
    assert a == b


def test_all_registered_engines_build(docs):
    for name in ENGINES:
        assert build_engine(name, docs).search("cat")


def test_load_corpus_reads_demo_and_errors(tmp_path):
    loaded = load_corpus(DEMO / "docs")
    assert "returns" in {d.id for d in loaded}
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "missing")
    with pytest.raises(ValueError, match="no .md"):
        load_corpus(tmp_path)

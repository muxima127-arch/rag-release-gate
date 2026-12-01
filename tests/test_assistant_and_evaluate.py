import json

import pytest

from rag_release_gate.assistant import IDK, Assistant, AssistantConfig
from rag_release_gate.cases import Case, load_cases
from rag_release_gate.evaluate import evaluate, evaluate_case, pass_rates
from rag_release_gate.retrievers import build_engine


@pytest.fixture
def assistant(docs):
    return Assistant(build_engine("bm25", docs))


def test_answers_with_citation(assistant):
    a = assistant.ask("How many hours does a cat sleep a day?")
    assert not a.abstained
    assert a.citations == ["cats"]
    assert "15 hours" in a.text and "[cats]" in a.text


def test_abstains_when_nothing_matches(assistant):
    a = assistant.ask("What is the capital of Peru?")
    assert a.abstained and a.text == IDK and a.citations == []


def test_abstains_on_weak_partial_match(assistant):
    # "cats" matches one of four content terms, below the 0.6 coverage floor.
    assert assistant.ask("Do cats enjoy skydiving festivals?").abstained


def test_abstains_on_empty_question(assistant):
    assert assistant.ask("").abstained


def test_cites_second_document_when_it_covers_the_question(docs):
    a = Assistant(build_engine("bm25", docs)).ask("Do cats and dogs need walks and sleep?")
    assert a.citations[0] in {"cats", "dogs"}
    assert len(a.citations) == 2


def test_max_citations_is_respected(docs):
    cfg = AssistantConfig(max_citations=1)
    a = Assistant(build_engine("bm25", docs), cfg).ask("Do cats and dogs need walks and sleep?")
    assert len(a.citations) == 1


def test_case_kinds_pass_and_fail(assistant):
    ok = evaluate_case(assistant, Case("1", "answerable", "cat sleep hours", ("cats",)))
    wrong = evaluate_case(assistant, Case("2", "answerable", "cat sleep hours", ("dogs",)))
    idk = evaluate_case(assistant, Case("3", "unanswerable", "capital of Peru"))
    hallucinated = evaluate_case(assistant, Case("4", "unanswerable", "how often do dogs bark"))
    cite = evaluate_case(assistant, Case("5", "citation", "cat sleep hours", (), ("birds",)))
    assert [r.passed for r in (ok, wrong, idk, hallucinated, cite)] == [
        True,
        False,
        True,
        False,
        False,
    ]
    assert "answered instead of abstaining" in hallucinated.reason
    assert "missing citations" in cite.reason


def test_answerable_case_fails_when_assistant_abstains(assistant):
    r = evaluate_case(assistant, Case("1", "answerable", "capital of Peru", ("cats",)))
    assert not r.passed and r.abstained


def test_pass_rates(assistant):
    cases = [
        Case("1", "answerable", "cat sleep hours", ("cats",)),
        Case("2", "answerable", "cat sleep hours", ("dogs",)),
        Case("3", "unanswerable", "capital of Peru"),
    ]
    rates = pass_rates(evaluate(assistant, cases))
    assert rates == {"answerable": 0.5, "unanswerable": 1.0, "overall": pytest.approx(2 / 3)}
    assert pass_rates([]) == {}


def _write(tmp_path, *lines):
    p = tmp_path / "c.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_load_cases_skips_comments_and_blank_lines(tmp_path):
    row = json.dumps({"id": "a", "type": "unanswerable", "question": "q?"})
    assert len(load_cases(_write(tmp_path, "# note", "", row))) == 1


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"id": "a", "type": "weird", "question": "q"}, "unknown type"),
        ({"id": "a", "type": "answerable", "question": "q"}, "expected_sources"),
        ({"id": "a", "type": "citation", "question": "q"}, "must_cite"),
        ({"id": "a", "type": "unanswerable", "question": "q", "must_cite": ["x"]}, "must not"),
        ({"id": "", "type": "unanswerable", "question": "q"}, "'id'"),
    ],
)
def test_load_cases_validation(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        load_cases(_write(tmp_path, json.dumps(row)))


def test_load_cases_rejects_duplicates_bad_json_and_empty(tmp_path):
    row = json.dumps({"id": "a", "type": "unanswerable", "question": "q"})
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(_write(tmp_path, row, row))
    with pytest.raises(ValueError, match="invalid JSON"):
        load_cases(_write(tmp_path, "{nope"))
    with pytest.raises(ValueError, match="no cases"):
        load_cases(_write(tmp_path, "# only a comment"))


def test_string_instead_of_list_in_sources_is_rejected(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(
        json.dumps({"id": "a", "type": "answerable", "question": "q", "expected_sources": "cats"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be a list of document ids"):
        load_cases(p)


def test_duplicate_source_ids_are_rejected(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(
        json.dumps({"id": "a", "type": "citation", "question": "q", "must_cite": ["x", "x"]})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate ids"):
        load_cases(p)


def test_evaluate_rejects_unknown_document_id(assistant):
    case = Case("a", "answerable", "How long do cats sleep?", expected_sources=("ghost",))
    with pytest.raises(ValueError, match="unknown document ids"):
        evaluate(assistant, [case])


def test_evaluate_rejects_must_cite_above_max_citations(assistant):
    case = Case("c", "citation", "q", must_cite=("cats", "dogs", "birds"))
    with pytest.raises(ValueError, match="could never pass"):
        evaluate(assistant, [case])


def test_two_document_citation_case_can_pass(docs):
    a = Assistant(build_engine("bm25", docs))
    case = Case(
        "c", "citation", "Do cats and dogs need walks and sleep?", must_cite=("cats", "dogs")
    )
    assert evaluate(a, [case])[0].passed

"""Run cases against an assistant and produce per-case results and aggregates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .assistant import Assistant
from .cases import ANSWERABLE, KINDS, UNANSWERABLE, Case


@dataclass(frozen=True)
class CaseResult:
    id: str
    kind: str
    passed: bool
    reason: str
    retrieved: list[str]
    citations: list[str]
    abstained: bool


def evaluate_case(assistant: Assistant, case: Case) -> CaseResult:
    ans = assistant.ask(case.question)
    retrieved = [h.doc_id for h in ans.hits]
    if case.kind == UNANSWERABLE:
        ok = ans.abstained
        reason = "abstained" if ok else f"answered instead of abstaining (cited {ans.citations})"
    elif ans.abstained:
        ok, reason = False, "abstained on an answerable question"
    elif case.kind == ANSWERABLE:
        missing = [s for s in case.expected_sources if s not in retrieved]
        wrong_cite = not set(case.expected_sources) & set(ans.citations)
        ok = not missing and not wrong_cite
        if missing:
            reason = f"expected source missing from top-{len(retrieved)}: {missing}"
        elif wrong_cite:
            reason = f"answer did not cite any expected source (cited {ans.citations})"
        else:
            reason = "expected source retrieved and cited"
    else:
        missing = [s for s in case.must_cite if s not in ans.citations]
        ok = not missing
        reason = "all required citations present" if ok else f"missing citations: {missing}"
    return CaseResult(case.id, case.kind, ok, reason, retrieved, ans.citations, ans.abstained)


def evaluate(assistant: Assistant, cases: list[Case]) -> list[CaseResult]:
    return [evaluate_case(assistant, c) for c in cases]


def pass_rates(results: list[CaseResult]) -> dict[str, float]:
    """Pass rate per case type. Types with no cases are omitted."""
    rates: dict[str, float] = {}
    for kind in KINDS:
        group = [r for r in results if r.kind == kind]
        if group:
            rates[kind] = sum(r.passed for r in group) / len(group)
    if results:
        rates["overall"] = sum(r.passed for r in results) / len(results)
    return rates


def results_to_json(engine: str, results: list[CaseResult]) -> dict[str, Any]:
    return {
        "engine": engine,
        "pass_rates": pass_rates(results),
        "cases": [asdict(r) for r in results],
    }


def results_from_json(data: dict[str, Any]) -> list[CaseResult]:
    return [CaseResult(**c) for c in data["cases"]]

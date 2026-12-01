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


def validate_cases(assistant: Assistant, cases: list[Case]) -> None:
    """Reject cases that reference unknown documents or can never pass."""
    known = {d.id for d in assistant.retriever.docs}
    limit = assistant.config.max_citations
    for c in cases:
        unknown = [s for s in (*c.expected_sources, *c.must_cite) if s not in known]
        if unknown:
            raise ValueError(f"case {c.id}: unknown document ids {unknown}")
        if len(c.must_cite) > limit:
            raise ValueError(
                f"case {c.id}: must_cite lists {len(c.must_cite)} documents but the "
                f"assistant cites at most {limit}, so it could never pass"
            )


def evaluate(assistant: Assistant, cases: list[Case]) -> list[CaseResult]:
    validate_cases(assistant, cases)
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


_RESULT_FIELDS = {
    "id": str,
    "kind": str,
    "passed": bool,
    "reason": str,
    "retrieved": list,
    "citations": list,
    "abstained": bool,
}


def results_from_json(data: Any) -> list[CaseResult]:
    """Rebuild results from a saved JSON file. Any malformed shape raises ValueError."""
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("saved results must be an object with a 'cases' list")
    out: list[CaseResult] = []
    for n, c in enumerate(data["cases"]):
        if not isinstance(c, dict):
            raise ValueError(f"saved results: case #{n} is not an object")
        bad = [k for k, t in _RESULT_FIELDS.items() if not isinstance(c.get(k), t)]
        if bad:
            raise ValueError(f"saved results: case #{n} has missing or invalid fields {bad}")
        if set(c) - set(_RESULT_FIELDS):
            raise ValueError(f"saved results: case #{n} has unknown fields")
        out.append(CaseResult(**c))
    return out

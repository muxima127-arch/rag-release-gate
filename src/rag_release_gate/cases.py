"""Evaluation cases, one JSON object per line (JSONL)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ANSWERABLE = "answerable"
UNANSWERABLE = "unanswerable"
CITATION = "citation"
KINDS = (ANSWERABLE, UNANSWERABLE, CITATION)


@dataclass(frozen=True)
class Case:
    id: str
    kind: str
    question: str
    # answerable: every listed source must appear in the retrieved top-k.
    expected_sources: tuple[str, ...] = ()
    # citation: every listed source must appear in the answer's citations.
    must_cite: tuple[str, ...] = ()


def _id_list(where: str, raw: dict[str, Any], key: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{where}: '{key}' must be a list of document ids")
    if len(set(value)) != len(value):
        raise ValueError(f"{where}: '{key}' has duplicate ids")
    return tuple(value)


def _parse(line_no: int, raw: dict[str, Any]) -> Case:
    where = f"line {line_no}"
    for key in ("id", "type", "question"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError(f"{where}: missing or empty '{key}'")
    kind = raw["type"]
    if kind not in KINDS:
        raise ValueError(f"{where}: unknown type '{kind}', expected one of {', '.join(KINDS)}")
    expected = _id_list(where, raw, "expected_sources")
    cite = _id_list(where, raw, "must_cite")
    if kind == ANSWERABLE and not expected:
        raise ValueError(f"{where}: answerable case needs 'expected_sources'")
    if kind == CITATION and not cite:
        raise ValueError(f"{where}: citation case needs 'must_cite'")
    if kind == UNANSWERABLE and (expected or cite):
        raise ValueError(f"{where}: unanswerable case must not list sources")
    return Case(raw["id"], kind, raw["question"], expected, cite)


def load_cases(path: Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"line {n}: invalid JSON ({e.msg})") from e
        case = _parse(n, raw)
        if case.id in seen:
            raise ValueError(f"line {n}: duplicate case id '{case.id}'")
        seen.add(case.id)
        cases.append(case)
    if not cases:
        raise ValueError(f"no cases in {path}")
    return cases

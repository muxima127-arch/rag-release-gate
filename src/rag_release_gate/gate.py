"""Compare a candidate against a baseline and decide whether the change may ship."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cases import KINDS
from .evaluate import CaseResult, pass_rates


@dataclass(frozen=True)
class GateConfig:
    # Absolute floor for the candidate's pass rate per type (and "overall").
    min_pass_rate: dict[str, float] = field(
        default_factory=lambda: {"answerable": 0.8, "unanswerable": 0.8, "citation": 0.8}
    )
    # Largest tolerated drop in pass rate versus the baseline, per type (and "overall").
    max_drop: float = 0.05
    # Number of cases that passed on the baseline and fail on the candidate.
    max_regressions: int = 0


def load_gate_config(path: Path) -> GateConfig:
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    known = {"min_pass_rate", "max_drop", "max_regressions"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown gate config keys: {sorted(unknown)}")
    default = GateConfig()
    floors = raw.get("min_pass_rate", default.min_pass_rate)
    if not isinstance(floors, dict):
        raise ValueError("min_pass_rate must be an object")
    valid_keys = {*KINDS, "overall"}
    unknown_floors = set(floors) - valid_keys
    if unknown_floors:
        raise ValueError(
            f"unknown min_pass_rate keys: {sorted(unknown_floors)} (valid: {sorted(valid_keys)})"
        )
    try:
        parsed_floors = {k: float(v) for k, v in floors.items()}
        max_drop = float(raw.get("max_drop", default.max_drop))
        max_regressions = int(raw.get("max_regressions", default.max_regressions))
    except (TypeError, ValueError) as e:
        raise ValueError(f"gate config has a non-numeric value ({e})") from e
    return GateConfig(parsed_floors, max_drop, max_regressions)


@dataclass(frozen=True)
class GateDecision:
    blocked: bool
    violations: list[str]
    regressed: list[CaseResult]
    fixed: list[str]
    baseline_rates: dict[str, float]
    candidate_rates: dict[str, float]


def decide(
    baseline: list[CaseResult], candidate: list[CaseResult], config: GateConfig
) -> GateDecision:
    base = {r.id: r for r in baseline}
    cand = {r.id: r for r in candidate}
    if set(base) != set(cand):
        diff = sorted(set(base) ^ set(cand))
        raise ValueError(f"baseline and candidate cover different cases: {diff}")

    regressed = [cand[i] for i in cand if base[i].passed and not cand[i].passed]
    fixed = [i for i in cand if not base[i].passed and cand[i].passed]
    base_rates, cand_rates = pass_rates(baseline), pass_rates(candidate)

    violations: list[str] = []
    for kind, floor in config.min_pass_rate.items():
        if kind in cand_rates and cand_rates[kind] < floor:
            violations.append(
                f"{kind} pass rate {cand_rates[kind]:.2f} is below the floor {floor:.2f}"
            )
    for kind, rate in cand_rates.items():
        drop = base_rates.get(kind, rate) - rate
        if drop > config.max_drop + 1e-9:
            violations.append(f"{kind} pass rate dropped {drop:.2f} (limit {config.max_drop:.2f})")
    if len(regressed) > config.max_regressions:
        violations.append(f"{len(regressed)} regressed cases (limit {config.max_regressions})")
    return GateDecision(bool(violations), violations, regressed, fixed, base_rates, cand_rates)


def render_report(baseline_name: str, candidate_name: str, d: GateDecision) -> str:
    lines = [f"Release gate: baseline={baseline_name} candidate={candidate_name}", ""]
    lines.append(f"{'type':<14}{'baseline':>10}{'candidate':>11}{'delta':>8}")
    for kind, cand_rate in d.candidate_rates.items():
        b = d.baseline_rates.get(kind, 0.0)
        lines.append(f"{kind:<14}{b:>10.2f}{cand_rate:>11.2f}{cand_rate - b:>+8.2f}")
    lines.append("")
    lines.append(f"Regressed cases ({len(d.regressed)}):")
    for r in d.regressed:
        lines.append(f"  {r.id} [{r.kind}] {r.reason}")
    if not d.regressed:
        lines.append("  none")
    if d.fixed:
        lines.append(f"Fixed cases: {', '.join(d.fixed)}")
    lines.append("")
    if d.blocked:
        lines.append("DECISION: BLOCKED")
        lines.extend(f"  - {v}" for v in d.violations)
    else:
        lines.append("DECISION: PASS")
    return "\n".join(lines)

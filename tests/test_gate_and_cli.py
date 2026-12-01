import json

import pytest

from rag_release_gate.cli import main
from rag_release_gate.evaluate import CaseResult
from rag_release_gate.gate import GateConfig, decide, load_gate_config, render_report

from .conftest import DEMO

DOCS = str(DEMO / "docs")
CASES = str(DEMO / "cases.jsonl")
GATE = str(DEMO / "gate.json")


def res(id_, passed, kind="answerable"):
    return CaseResult(id_, kind, passed, "r", [], [], False)


def test_identical_runs_pass():
    runs = [res("a", True), res("b", True, "unanswerable")]
    d = decide(runs, runs, GateConfig())
    assert not d.blocked and d.regressed == [] and d.fixed == []


def test_single_regression_blocks_with_zero_tolerance():
    base = [res(str(i), True) for i in range(20)]
    cand = [res("0", False), *base[1:]]
    d = decide(base, cand, GateConfig(min_pass_rate={}, max_drop=1.0, max_regressions=0))
    assert d.blocked
    assert [r.id for r in d.regressed] == ["0"]
    assert any("regressed cases" in v for v in d.violations)


def test_tolerated_regression_passes_when_limits_allow_it():
    base = [res(str(i), True) for i in range(20)]
    cand = [res("0", False), *base[1:]]
    cfg = GateConfig(min_pass_rate={"answerable": 0.9}, max_drop=0.05, max_regressions=1)
    assert not decide(base, cand, cfg).blocked  # drop is exactly 0.05, at the limit


def test_drop_just_over_the_limit_blocks():
    base = [res(str(i), True) for i in range(20)]
    cand = [res("0", False), res("1", False), *base[2:]]
    cfg = GateConfig(min_pass_rate={}, max_drop=0.05, max_regressions=5)
    d = decide(base, cand, cfg)
    assert d.blocked and any("dropped" in v for v in d.violations)


def test_floor_blocks_even_without_regressions():
    runs = [res("a", True), res("b", False)]
    d = decide(runs, runs, GateConfig(min_pass_rate={"answerable": 0.8}))
    assert d.blocked and d.regressed == []


def test_pre_existing_failures_are_not_regressions_and_fixes_are_listed():
    base = [res("a", False), res("b", True)]
    cand = [res("a", True), res("b", True)]
    d = decide(base, cand, GateConfig(min_pass_rate={}))
    assert not d.blocked and d.fixed == ["a"]


def test_mismatched_case_sets_raise():
    with pytest.raises(ValueError, match="different cases"):
        decide([res("a", True)], [res("b", True)], GateConfig())


def test_report_mentions_regressions_and_decision():
    base, cand = [res("a", True)], [res("a", False)]
    text = render_report("x", "y", decide(base, cand, GateConfig()))
    assert "DECISION: BLOCKED" in text and "a [answerable]" in text


def test_load_gate_config(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"max_drop": 0.1, "max_regressions": 2}), encoding="utf-8")
    cfg = load_gate_config(p)
    assert (cfg.max_drop, cfg.max_regressions) == (0.1, 2)
    p.write_text(json.dumps({"typo": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown gate config keys"):
        load_gate_config(p)


def test_cli_same_engine_passes(capsys):
    code = main(["gate", "--docs", DOCS, "--cases", CASES, "--candidate", "bm25", "--config", GATE])
    assert code == 0 and "DECISION: PASS" in capsys.readouterr().out


def test_cli_equivalent_engine_passes():
    args = ["gate", "--docs", DOCS, "--cases", CASES, "--candidate", "tfidf", "--config", GATE]
    assert main(args) == 0


def test_cli_demo_regression_is_blocked(capsys):
    args = ["gate", "--docs", DOCS, "--cases", CASES, "--candidate", "head_only", "--config", GATE]
    assert main(args) == 1
    out = capsys.readouterr().out
    assert "DECISION: BLOCKED" in out and "a05 [answerable]" in out


def test_cli_saved_baseline_roundtrip(tmp_path, capsys):
    saved = tmp_path / "base.json"
    assert (
        main(["run", "--docs", DOCS, "--cases", CASES, "--engine", "bm25", "--out", str(saved)])
        == 0
    )
    capsys.readouterr()
    args = [
        "gate",
        "--docs",
        DOCS,
        "--cases",
        CASES,
        "--baseline-file",
        str(saved),
        "--candidate",
        "head_only",
        "--config",
        GATE,
    ]
    assert main(args) == 1


def test_cli_bad_input_exits_2(capsys, tmp_path):
    assert main(["run", "--docs", str(tmp_path / "nope"), "--cases", CASES]) == 2
    assert "error:" in capsys.readouterr().err

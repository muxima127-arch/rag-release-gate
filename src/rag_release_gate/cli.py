"""Command line entry point: `rrg run` and `rrg gate`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .assistant import Assistant
from .cases import load_cases
from .corpus import load_corpus
from .evaluate import CaseResult, evaluate, results_from_json, results_to_json
from .gate import GateConfig, decide, load_gate_config, render_report
from .retrievers import ENGINES, build_engine


def _run_engine(engine: str, docs_dir: Path, cases_path: Path) -> list[CaseResult]:
    docs = load_corpus(docs_dir)
    cases = load_cases(cases_path)
    return evaluate(Assistant(build_engine(engine, docs)), cases)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rrg", description="Release gate for RAG assistants.")
    sub = p.add_subparsers(dest="command", required=True)
    engines = sorted(ENGINES)

    run = sub.add_parser("run", help="evaluate one engine and print per-case results")
    run.add_argument("--docs", type=Path, required=True)
    run.add_argument("--cases", type=Path, required=True)
    run.add_argument("--engine", choices=engines, default="bm25")
    run.add_argument("--out", type=Path, help="write results JSON (usable as a saved baseline)")

    gate = sub.add_parser("gate", help="compare candidate with baseline; exit 1 if blocked")
    gate.add_argument("--docs", type=Path, required=True)
    gate.add_argument("--cases", type=Path, required=True)
    gate.add_argument("--baseline", choices=engines, default="bm25")
    gate.add_argument("--baseline-file", type=Path, help="saved results JSON instead of --baseline")
    gate.add_argument("--candidate", choices=engines, required=True)
    gate.add_argument("--config", type=Path, help="gate thresholds JSON (defaults are built in)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            results = _run_engine(args.engine, args.docs, args.cases)
            for r in results:
                print(f"{'PASS' if r.passed else 'FAIL'}  {r.id:<6} {r.kind:<13} {r.reason}")
            data = results_to_json(args.engine, results)
            print("\n" + "  ".join(f"{k}={v:.2f}" for k, v in data["pass_rates"].items()))
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            return 0

        config = load_gate_config(args.config) if args.config else GateConfig()
        if args.baseline_file:
            saved = json.loads(args.baseline_file.read_text(encoding="utf-8"))
            baseline = results_from_json(saved)
            base_name = str(saved.get("engine", "saved-baseline"))
        else:
            baseline = _run_engine(args.baseline, args.docs, args.cases)
            base_name = args.baseline
        candidate = _run_engine(args.candidate, args.docs, args.cases)
        decision = decide(baseline, candidate, config)
        print(render_report(base_name, args.candidate, decision))
        return 1 if decision.blocked else 0
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

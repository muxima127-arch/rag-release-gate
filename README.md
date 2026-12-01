# rag-release-gate

A release gate for assistants that answer from documents. It compares a candidate version of your search engine against a baseline on three kinds of questions, prints which questions regressed, and exits with code 1 when the change falls under thresholds you define.

Status: prototype. Not production-ready. No LLM and no network are involved.

## The problem

Teams that ship a support or knowledge assistant change the retrieval layer often: a new chunker, a different index, a tuned ranking. Each change can silently break answers that worked yesterday. An average quality score hides this, because one improvement can mask three regressions.

The failures that hurt most are specific:

- The right document is no longer retrieved, or no longer cited.
- The assistant answers a question the documents do not cover, instead of saying "I do not know".
- The assistant says "I do not know" to a question the documents do cover.

`rag-release-gate` turns those into test cases (JSONL), runs them against a baseline and a candidate with a deterministic local retriever (BM25 or TF-IDF, implemented in this repo), and blocks the change when the report crosses your thresholds. It evaluates source retrieval, citations and abstention. It does not grade answer wording, which makes it cheap, stable and runnable in CI with no credentials.

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`; the package itself has no runtime dependencies.

```
uv sync --locked
```

## Case types

| type | what must hold |
| --- | --- |
| `answerable` | every `expected_sources` document is in the retrieved top-k, the assistant does not abstain, and it cites at least one expected source |
| `unanswerable` | the assistant abstains ("I do not know based on the available documents.") |
| `citation` | the answer cites every document in `must_cite` |

Cases live in a JSONL file, one object per line (`#` lines are comments). See `demo/cases.jsonl`.

## Reproducible example (synthetic data)

`demo/docs/` has 10 invented support documents for a fictional bike shop ("Acme Cycles"). `demo/cases.jsonl` has 25 cases: 10 answerable, 8 unanswerable, 7 citation (c07 must cite two documents). `demo/gate.json` holds the thresholds: pass rate floors per type (0.80, overall 0.85), a maximum drop of 0.05 versus the baseline, and zero tolerated regressed cases.

Baseline run with BM25:

```
uv run rrg run --docs demo/docs --cases demo/cases.jsonl --engine bm25
```

Real output (the `exit=N` lines in this README are the shell exit code, appended when the output was captured):

```
PASS  a01    answerable    expected source retrieved and cited
PASS  a02    answerable    expected source retrieved and cited
PASS  a03    answerable    expected source retrieved and cited
PASS  a04    answerable    expected source retrieved and cited
PASS  a05    answerable    expected source retrieved and cited
PASS  a06    answerable    expected source retrieved and cited
PASS  a07    answerable    expected source retrieved and cited
PASS  a08    answerable    expected source retrieved and cited
FAIL  a09    answerable    abstained on an answerable question
PASS  a10    answerable    expected source retrieved and cited
PASS  u01    unanswerable  abstained
PASS  u02    unanswerable  abstained
PASS  u03    unanswerable  abstained
PASS  u04    unanswerable  abstained
PASS  u05    unanswerable  abstained
PASS  u06    unanswerable  abstained
PASS  u07    unanswerable  abstained
PASS  u08    unanswerable  abstained
PASS  c01    citation      all required citations present
PASS  c02    citation      all required citations present
PASS  c03    citation      all required citations present
PASS  c04    citation      all required citations present
PASS  c05    citation      all required citations present
PASS  c06    citation      all required citations present
PASS  c07    citation      all required citations present

answerable=0.90  unanswerable=1.00  citation=1.00  overall=0.96
exit=0
```

`a09` fails on the baseline: the question says "pay in installments" and the document says "Payments ... paid in 3 installments", so only one of the question's content terms matches and the assistant abstains. It is a known lexical gap. Because it fails on both sides, it is not counted as a regression.

A healthy candidate (TF-IDF ranking over the same index):

```
uv run rrg gate --docs demo/docs --cases demo/cases.jsonl --candidate tfidf --config demo/gate.json
```

```
Release gate: baseline=bm25 candidate=tfidf

type            baseline  candidate   delta
answerable          0.90       0.90   +0.00
unanswerable        1.00       1.00   +0.00
citation            1.00       1.00   +0.00
overall             0.96       0.96   +0.00

Regressed cases (0):
  none

DECISION: PASS
exit=0
```

## Deliberately provoked failure

The `head_only` engine is a worse search engine on purpose. It indexes only the first 12 tokens of each document, as a chunker that truncates would. Swap it in as the candidate:

```
uv run rrg gate --docs demo/docs --cases demo/cases.jsonl --candidate head_only --config demo/gate.json
```

Expected result: the gate names the regressed questions and blocks (exit code 1). Real output:

```
Release gate: baseline=bm25 candidate=head_only

type            baseline  candidate   delta
answerable          0.90       0.60   -0.30
unanswerable        1.00       1.00   +0.00
citation            1.00       0.14   -0.86
overall             0.96       0.60   -0.36

Regressed cases (9):
  a05 [answerable] abstained on an answerable question
  a06 [answerable] abstained on an answerable question
  a07 [answerable] abstained on an answerable question
  c01 [citation] abstained on an answerable question
  c02 [citation] abstained on an answerable question
  c03 [citation] abstained on an answerable question
  c04 [citation] abstained on an answerable question
  c06 [citation] abstained on an answerable question
  c07 [citation] abstained on an answerable question

DECISION: BLOCKED
  - answerable pass rate 0.60 is below the floor 0.80
  - citation pass rate 0.14 is below the floor 0.80
  - overall pass rate 0.60 is below the floor 0.85
  - answerable pass rate dropped 0.30 (limit 0.05)
  - citation pass rate dropped 0.86 (limit 0.05)
  - overall pass rate dropped 0.36 (limit 0.05)
  - 9 regressed cases (limit 0)
exit=1
```

All regressed cases here fail the same way (the assistant abstains). The demo does not show a wrong-source or missing-citation regression; the unit tests cover those failure modes, the demo does not.

Note that `unanswerable` stays at 1.00. A worse engine abstains more, so it looks perfect on questions that have no answer. This is why the three case types are measured separately and why regressions on answerable and citation cases are what blocks the change.

## Technical decision: abstain on term coverage, not on a score threshold

The assistant abstains when the top document contains less than 60% of the question's distinct content terms (`AssistantConfig.min_coverage`). The alternative was a threshold on the retriever score.

- BM25 and TF-IDF scores are not comparable across questions: they depend on query length and on how rare the terms are. One global score cutoff either lets unrelated short queries through or rejects long valid ones.
- Coverage is a ratio in [0, 1], explained in one sentence, identical for every engine, and computed from the tokens the engine actually indexed. That last point is what lets the `head_only` demo surface as a real regression.
- Trade-off accepted: coverage is purely lexical. A paraphrase with different vocabulary falls under the threshold and the assistant wrongly abstains (case `a09` above). A question that reuses document words but asks for something the documents do not say can be answered wrongly. Embedding-based similarity would handle paraphrase better, but it would add a model, non-determinism and a dependency, which defeats a CI gate that must give the same answer every run.

## Using it on your own system

Put your documents as `.md` files in a directory (the file name without extension is the document id), write cases in JSONL, and write a gate config:

```
{"min_pass_rate": {"answerable": 0.8, "unanswerable": 0.8, "citation": 0.8, "overall": 0.85},
 "max_drop": 0.05, "max_regressions": 0}
```

To compare against a stored baseline instead of re-running one:

```
uv run rrg run --docs docs --cases cases.jsonl --engine bm25 --out out/baseline.json
uv run rrg gate --docs docs --cases cases.jsonl --baseline-file out/baseline.json --candidate tfidf
```

Exit codes: 0 pass, 1 blocked, 2 invalid input (bad path, malformed case file or baseline file, unknown or mistyped config key, a case that names an unknown document or lists more `must_cite` documents than the assistant cites).

To gate your own retriever, subclass `Retriever` in `src/rag_release_gate/retrievers.py` and register it in `ENGINES`. There is no plugin loader yet.

## Tests

```
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy
```

Tests are deterministic, need no network and no credentials. They cover tokenization, hand-checked BM25 idf, ranking, ties, empty corpus and empty query, abstention on no match and on partial match, each case type passing and failing, case-file validation, gate thresholds (at the limit and just over it), and the CLI exit codes for pass, block and bad input (missing docs directory, malformed baseline file, bad gate config, case referencing an unknown document), and rejection of `min_pass_rate` keys that are not a case type or `overall`.

Results from the last local run (macOS, Apple M2, Python 3.12.13 managed by uv, pytest 9.2.0, ruff 0.17.6):

```
...................................................................      [100%]
67 passed in 0.10s
```

## What was and was not verified

- Run locally: ruff check, ruff format --check, mypy (strict), pytest, and the three demo commands above.
- PENDING: the GitHub Actions workflow in `.github/workflows/ci.yml` is validated as YAML only. It has not run on GitHub yet, so the Python 3.11 and 3.13 matrix entries and the `astral-sh/setup-uv` action usage are untested. Local runs used Python 3.12 only.
- Integrations: none. There is no database, LLM or HTTP call anywhere, so there are no mocks either.
- No performance numbers are reported.

## Limitations

- Retrieval is lexical only (tokenization, light English plural stemming, English stopwords). Other languages and paraphrase are not handled.
- The "assistant" is extractive: it picks the best sentence from the cited documents. It tests retrieval, citation and abstention behaviour, not the wording of a generated answer.
- Cases are authored by hand against the corpus. The demo cases were written for the demo documents and are not a benchmark of anything.
- `HeadOnly` is a synthetic regression, chosen to make the demo fail; real regressions are usually subtler.
- Thresholds are only as good as the case set. 25 cases cannot detect small regressions.
- Only `.md` documents, whole-document retrieval (no chunking).

## License

MIT, see `LICENSE`.

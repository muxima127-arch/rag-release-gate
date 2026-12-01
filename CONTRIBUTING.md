# Contributing

Thanks for looking. This is a small prototype, so the rules are short.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```
uv sync --locked
```

## Before opening a pull request

```
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest -q
```

CI runs the same commands plus the two demo gate runs in `.github/workflows/ci.yml`.

## Guidelines

- Tests must be deterministic and must not use the network or any credentials.
- Retrievers must stay deterministic: same corpus and query, same ranking (ties broken by document id).
- New retrieval engines go in `src/rag_release_gate/retrievers.py` and in the `ENGINES` registry, with a test.
- Fixtures and demo data must be synthetic. No real documents, personal data or secret-shaped strings.
- Code, names and docs are in English.

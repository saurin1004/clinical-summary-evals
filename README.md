# clinical-summary-evals

An evaluation harness that compares LLMs on summarizing clinical notes. It scores
each summary for faithfulness to the note, coverage of key facts, format
compliance, latency and cost.

All notes are synthetic. No real patient data is used.

Work in progress. See [docs/spec.md](docs/spec.md) for the plan.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env   # then add API keys for the providers you want to run
```

## Tests

```bash
.venv/bin/pytest
.venv/bin/ruff check .
```

# clinical-summary-evals

An evaluation harness that compares LLMs on summarizing clinical notes. It scores
each summary for faithfulness to the note, coverage of key facts, format
compliance, latency and cost.

All notes are synthetic. No real patient data is used.

Work in progress. See [docs/spec.md](docs/spec.md) for the plan.

## Status

Done:

- Dataset schema and loader, 10 synthetic notes across 10 specialties with
  annotated diagnoses, medications (32 in total) and plan items
  ([datasets/synthetic_v1](datasets/synthetic_v1)).
- Deterministic metrics: number grounding, medication grounding, key-fact recall,
  format compliance.
- Provider interface, offline fake provider, runner that writes `results/<run_id>/`.
- OpenAI-compatible adapter (OpenRouter by default), model lineup in `models.toml`,
  and a cost guard that refuses runs estimated above a limit.

Not done yet: first real run, LLM judge, judge calibration against hand labels,
regression mode, the rest of the dataset (target 30-50 notes). Reference summaries
have not been hand-checked yet (`reviewed: false`).

## Data

Synthetic notes written for this project. MTSamples was considered, but its terms
of use were not checked for redistribution, so it is not included.

## Metrics

| Metric | What it checks | Why |
|---|---|---|
| Number grounding | Every number in the summary, with its unit, appears in the note | Catches changed doses and lab values |
| Medication grounding | Every drug named in the summary appears in the note (brand or generic) | Catches invented medications |
| Diagnosis / medication / plan recall | Annotated facts mentioned by name or alias | Catches omissions |
| Format compliance | Word limit (150) and `Diagnoses:`, `Medications:`, `Plan:` sections | Summaries go into fixed handoff templates |
| Latency p50/p95, cost per note | Measured around each API call; cost from token counts | Decides whether a model is usable at volume |

Known limits of the string-based checks: unit conversions are not handled ("1000 mg"
vs "1 g" counts as ungrounded), and plan items are often paraphrased, so plan recall
is a lower bound. The LLM judge (next step) covers paraphrased claims.

## Models

All models are called through OpenRouter, so one key (`OPENROUTER_API_KEY`) covers
every vendor and every call goes through the same code path. Routing adds some latency;
it applies to every model alike. Prices are from OpenRouter's models API on 2026-12-16.

| Model | Tier | $/M input | $/M output |
|---|---|---|---|
| openai/gpt-6.2-sol | frontier, mid price | 2.00 | 10.00 |
| google/gemini-4-hydrogen | frontier, mid price | 1.50 | 7.50 |
| qwen/qwen4-max | open-weight vendor flagship | 1.425 | 4.275 |
| deepseek/deepseek-v4.1-flash-1214 | cheap, most-used on OpenRouter | 0.035 | 0.22 |
| openai/gpt-6-luna | cheap | 0.10 | 0.50 |

Upper-bound cost for one run of all 5 models on the 10 notes: $0.25
(`run --dry-run`). Real cost is lower, since the bound assumes every response uses all
1024 output tokens.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env   # then add OPENROUTER_API_KEY
```

## Run

```bash
.venv/bin/clinical-summary-evals run --dry-run          # cost estimate, no calls
.venv/bin/clinical-summary-evals run                    # all models, all notes
.venv/bin/clinical-summary-evals run --model openai/gpt-6-luna --limit 2
```

A run stops before making calls if the estimate is above `--max-cost` (default $1)
or a key is missing.

## Offline run

```bash
.venv/bin/clinical-summary-evals run --fake
```

Runs two fake models with no API calls: one returns the reference summary, the other
doubles the first mg dose and drops the Plan section. Output on the 10 notes:

| Model | Num grounding | Med grounding | Dx recall | Med recall | Plan recall | Format ok |
|---|---|---|---|---|---|---|
| fake/reference | 1.000 | 1.000 | 1.000 | 1.000 | 0.760 | 1.000 |
| fake/corrupted | 0.810 | 1.000 | 1.000 | 1.000 | 0.070 | 0.000 |

The reference summaries score 0.760 on plan recall because the string match misses
paraphrased plan items.

## Tests

```bash
.venv/bin/pytest
.venv/bin/ruff check .
```

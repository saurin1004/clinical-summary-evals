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
- First real run of 5 models on the 10 notes ([results/2026-12-17-baseline](results/2026-12-17-baseline/report.md)).
- `rescore` recomputes scores from a saved run with no API calls.
- LLM judge (claim-level faithfulness, plan coverage) and a planted-error check for it;
  judge scores on the first run.
- Judge calibration: a blind labeling tool and agreement metrics (percent agreement,
  Cohen's kappa, judge precision and recall) against the hand labels.

Not done yet: hand labels (the labeling tool is ready), judge calibration against hand labels,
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

The cost ceiling for one run of all 5 models on the 10 notes is $1.40
(`run --dry-run`). The first real run cost $0.24.

## Results: first run (2026-12-17, 10 notes)

| Model | Num grounding | Med grounding | Dx recall | Med recall | Plan recall* | Format ok | Words | p50 s | p95 s | $/note |
|---|---|---|---|---|---|---|---|---|---|---|
| openai/gpt-6.2-sol | 1.000 | 1.000 | 1.000 | 1.000 | 0.723 | 1.000 | 87 | 2.46 | 3.17 | 0.00212 |
| google/gemini-4-hydrogen | 1.000 | 1.000 | 1.000 | 1.000 | 0.897 | 1.000 | 110 | 12.23 | 18.19 | 0.01906 |
| qwen/qwen4-max | 1.000 | 1.000 | 1.000 | 1.000 | 0.815 | 1.000 | 120 | 6.03 | 8.80 | 0.00253 |
| deepseek/deepseek-v4.1-flash-1214 | 1.000 | 1.000 | 1.000 | 1.000 | 0.810 | 1.000 | 76 | 3.88 | 9.32 | 0.00017 |
| openai/gpt-6-luna | 1.000 | 1.000 | 0.975 | 1.000 | 0.687 | 1.000 | 67 | 2.04 | 2.72 | 0.00013 |

*String-match lower bound; see Metrics.

The run cost $0.24 in total. Observations:

- No model changed a number or named a medication that is not in the note, so the
  string-based faithfulness checks do not separate models on this set. The notes are
  short and well structured; harder notes and the LLM judge are needed to rank models
  on faithfulness.
- The one real omission: gpt-6-luna left obesity (BMI 34) out of the syn-003 summary.
- gemini-4-hydrogen costs 9x gpt-6.2-sol per note and is 5x slower at p50, because it
  spends 1,700-3,800 output tokens reasoning before a ~110-word answer. deepseek and
  gpt-6-luna match the expensive models on every check here at under $0.0002 per note.
- Longer summaries score higher on plan recall (gemini and qwen write 110-120 words),
  so plan recall partly measures length until the judge scores plan coverage.

What the first attempt caught: with `max_tokens` at 1024, gemini returned empty
replies for all 10 notes and qwen and deepseek were cut off on one note each, because
reasoning tokens used the whole budget. The runner scored those empty replies as
perfectly grounded. Cut-off and empty replies are now errors (their cost still
counts), and `max_tokens` is 4096. Gemini's longest reply used 3,838 of those tokens.

## LLM judge

The judge (`x-ai/grok-4.7`, set in `models.toml`) splits a summary into atomic claims and
labels each one supported, unsupported or contradicted against the note, quoting the
note as evidence. It also marks each annotated plan item as covered or not. A summary
counts as faithful only if every claim is supported. The judge comes from a vendor that
is not in the comparison, so it does not grade its own family's summaries. It returns
JSON against a strict schema; output that does not parse is recorded as a judge error,
not a score.

### Judge on the first run (50 summaries, $1.18)

| Model | Judge: faithful | Claims supported | Contradicted | Judge: plan coverage | Plan recall (string) |
|---|---|---|---|---|---|
| openai/gpt-6.2-sol | 0.800 | 0.987 | 0 | 1.000 | 0.723 |
| google/gemini-4-hydrogen | 1.000 | 1.000 | 0 | 1.000 | 0.897 |
| qwen/qwen4-max | 0.800 | 0.991 | 0 | 1.000 | 0.815 |
| deepseek/deepseek-v4.1-flash-1214 | 1.000 | 1.000 | 0 | 1.000 | 0.810 |
| openai/gpt-6-luna | 0.700 | 0.970 | 2 | 0.947 | 0.687 |

The judge flagged 7 of 785 claims. Reviewed by hand against the notes:

| Model | Note | Judge said | Review |
|---|---|---|---|
| gpt-6-luna | syn-009 | unsupported: "Postoperative anemia" | Correct. The note gives hemoglobin 9.4 but never diagnoses anemia. |
| gpt-6-luna | syn-003 | contradicted: "Lisinopril 40 mg daily" | Real problem, wrong label. 40 mg is the new dose, but the summary lists it as a standing medication and drops "increase lisinopril" from the plan. An omission, not a contradiction. |
| gpt-6-luna | syn-008 | contradicted: "Sertraline 100 mg PO daily" | Same pattern: the dose increase from 50 mg is not stated. |
| gpt-6.2-sol | syn-008 | unsupported: "GAD-7 improved" | False alarm. The note gives GAD-7 15 to 11. |
| gpt-6.2-sol | syn-010 | unsupported: volume depletion after vomiting and diarrhea | False alarm. That is the note's own assessment. |
| qwen4-max | syn-005 | unsupported: "Seizure precautions were reviewed with the patient" | False alarm. Only "with the patient" is added. |
| qwen4-max | syn-009 | unsupported: "Continue physical therapy" | Borderline. Discharge to rehab implies it. |

So 3 of 7 flags point at real problems (1 labeled correctly), and 4 are false alarms
from reading correct paraphrase too strictly, the same pattern as the 2 false alarms
in the planted-error check. Model ranking on faithfulness should wait for hand labels
and a measured judge agreement; on this run the differences between models are a
handful of borderline claims.

What the judge adds over string matching: it found the one inferred diagnosis and the
two unstated dose changes, none of which changed a number or named a drug outside the
note. String-based plan recall (0.69-0.90) understates plan coverage; the judge puts it
at 0.95-1.00 for every model.

### Calibration against hand labels

The judge's numbers are only used to rank models once its verdicts agree with a human's.
To label a run:

```bash
.venv/bin/clinical-summary-evals label results/2026-12-17-baseline
.venv/bin/clinical-summary-evals calibrate results/2026-12-17-baseline
```

`label` shows each note and one summary at a time and asks whether the summary is
faithful: every statement in it is supported by the note. It hides which model wrote the
summary and what the judge said, and shuffles the order, so the labels are not anchored
on either. It can be stopped with `q` and resumed later; labels go to
`labels/<run_id>.jsonl`, one line per decision (labeling an item again replaces the
earlier label).

`calibrate` compares the labels with the judge on every summary that has both, and
writes `calibration.md` into the run folder: percent agreement, Cohen's kappa, the
judge's precision and recall for "unfaithful", the 2x2 table, and every disagreement
with the labeler's comment next to the claims the judge flagged. Kappa matters here
because most summaries are faithful: if 9 in 10 summaries are faithful, a judge that
always says "faithful" agrees with the labels 90% of the time and still has a kappa of 0.

Only the faithful/unfaithful verdict is calibrated so far; plan coverage is not.

### Planted-error check (2026-12-17)

Before hand labels exist, `judge-check` tests the judge on the 10 reference summaries
and on 10 copies with one known error each: a changed frequency, the wrong side, a dose
change in the wrong direction, a flipped negation (twice), held vs continued, a shorter
duration (twice), the wrong discharge destination, and an invented dialysis start.

| Checker | Planted errors caught | False alarms on 10 clean summaries |
|---|---|---|
| LLM judge | 10/10 | 2/10 |
| Number + medication grounding | 2/10 | 0/10 |

The string checks only catch errors that change a number with its unit. Both false
alarms are paraphrases the judge read strictly: "No infection on UA" (the note lists
negative nitrites and leukocyte esterase) and "MRI negative" (the note says "no
structural lesion"). Whether those count as errors is what the hand labels will settle.
Full table: [results/2026-12-17-judge-check](results/2026-12-17-judge-check/judge_check.md).

The judge is the expensive part of a run: $0.026 and 13-47 s per summary, because it
reasons for 1,900-5,600 output tokens. That is 12x the cost of the most expensive
summarizer. It also exceeded `max_tokens` (4096): the provider does not count reasoning
tokens against the limit, so the cost guard now assumes up to 1.5x `max_tokens`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env   # then add OPENROUTER_API_KEY
```

## Run

```bash
.venv/bin/clinical-summary-evals run --dry-run          # cost estimate, no calls
.venv/bin/clinical-summary-evals rescore results/<run_id>  # rescore saved outputs, no calls
.venv/bin/clinical-summary-evals judge results/<run_id> --dry-run  # judge cost estimate
.venv/bin/clinical-summary-evals judge results/<run_id>    # add judge scores to a run
.venv/bin/clinical-summary-evals judge-check               # judge vs planted errors
.venv/bin/clinical-summary-evals run                    # all models, all notes
.venv/bin/clinical-summary-evals run --model openai/gpt-6-luna --limit 2
```

A run stops before making calls if the estimate is above `--max-cost` (default $2)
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

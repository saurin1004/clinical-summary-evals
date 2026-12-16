# clinical-summary-evals spec

## Problem

LLMs are increasingly used to summarize clinical notes (discharge summaries,
progress notes, consult notes). A summary that drops a diagnosis, invents a
medication, or changes a dose is worse than no summary. Picking a model for this
job on vibes or on generic benchmarks says little about how it behaves on clinical
text.

Goal: an evaluation harness that runs several LLMs on the same set of clinical
notes and reports, per model:

- faithfulness: does every claim in the summary come from the note?
- coverage: are the key diagnoses, medications and plan items present?
- format: does the summary follow the requested length and structure?
- latency and cost per note.

The harness should be cheap to rerun, so a prompt or model change gets a number
attached, and it should be able to fail a CI job when quality regresses.

## Data

- Only public or synthetic notes. No real patient data, ever.
- v1 uses synthetic notes written for this project (`datasets/synthetic_v1/`).
  MTSamples was considered; its terms of use were not checked for redistribution,
  so it is not included. If it is added later, its license goes in the README.
- Each note carries hand-annotated key facts (diagnoses, medications with dose,
  plan items) and a reference summary. Reference summaries start as drafts with
  `reviewed: false` and are flipped to `true` once hand-checked.
- Target size: 30-50 notes across specialties and note types.

## Components

1. **Dataset** – JSONL loader with a strict schema; rejects malformed records and
   duplicate ids.
2. **Deterministic metrics** – no model calls:
   - number grounding: every number in the summary (doses, vitals, lab values,
     durations) appears in the note;
   - medication grounding: every medication named in the summary appears in the
     note;
   - key-fact recall: share of annotated diagnoses and medications that the
     summary mentions (by name or alias);
   - format: word count under the limit, required section headings present.
3. **Model runner** – one `Provider` interface (`complete(request) -> completion`
   with text, token counts and latency); one adapter per API; a fake provider for
   tests. Cost is computed from token counts and a per-model price table.
4. **LLM judge** – scores each summary for faithfulness (claim-level: supported,
   unsupported, contradicted) and coverage of plan items, which string matching
   handles poorly.
5. **Judge calibration** – a hand-labeled subset (user labels each summary
   faithful / unfaithful and lists missed facts). Report the judge's agreement with
   the hand labels (percent agreement and Cohen's kappa). A judge that disagrees
   with the human labels is not used to rank models.
6. **Reports** – each run writes `results/<run_id>/results.json` (per-note,
   per-model scores and raw outputs) and `results/<run_id>/report.md` (a
   comparison table).
7. **Regression mode** – compare a run with a saved baseline; exit non-zero if any
   tracked metric drops by more than a configured threshold.

## Why each metric

- **Number grounding** catches the most dangerous error class, a changed dose or
  lab value, for free and with no judge bias.
- **Medication grounding** catches invented drugs, which a judge can miss when the
  summary reads fluently.
- **Key-fact recall** measures omissions; a faithful summary that leaves out the
  main diagnosis is still a bad summary.
- **Format** matters because summaries feed into fixed UI slots and handoff
  templates; a model that ignores the length limit is hard to deploy.
- **LLM-judge faithfulness** covers paraphrased claims that string matching cannot
  check ("kidney function worsened" vs "creatinine rose from 1.1 to 1.9").
- **Latency and cost** decide whether a model is usable at volume.

## Non-goals

- Clinical decision support. Summaries are evaluated, not acted on.
- Training or fine-tuning models.

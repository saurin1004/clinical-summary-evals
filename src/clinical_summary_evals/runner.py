"""Run every provider over every note, score the outputs, write results.

Latency is measured here with a monotonic clock around `Provider.complete`, so it is
comparable across providers.
"""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from clinical_summary_evals.dataset import Note
from clinical_summary_evals.metrics import DEFAULT_FORMAT, FormatSpec, score_summary
from clinical_summary_evals.providers import (
    CompletionRequest,
    Price,
    Provider,
    complete_with_retries,
)

SYSTEM_PROMPT = (
    "You summarize clinical notes for a clinician handoff. Use only information stated in the "
    "note. Do not add diagnoses, medications, doses or numbers that are not in the note."
)

PROMPT_TEMPLATE = """Summarize the clinical note below in at most {max_words} words.

Use exactly these sections, each starting on its own line:
{headings}

Under Medications, give each medication with its dose and frequency as written in the note.

<note>
{note}
</note>"""


def build_request(note: Note, spec: FormatSpec) -> CompletionRequest:
    headings = "\n".join(f"{h}:" for h in spec.required_headings)
    prompt = PROMPT_TEMPLATE.format(max_words=spec.max_words, headings=headings, note=note.text)
    return CompletionRequest(system=SYSTEM_PROMPT, prompt=prompt, note_id=note.id)


@dataclass
class NoteResult:
    note_id: str
    model: str
    summary: str | None
    error: str | None
    latency_s: float | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    scores: dict | None
    attempts: int = 1
    judge: dict | None = None  # filled in by `judge`, see judge.py


@dataclass
class ModelSpec:
    provider: Provider
    price: Price | None = None


@dataclass
class RunResult:
    run_id: str
    created_at: str
    format_spec: FormatSpec
    notes: list[str]
    results: list[NoteResult] = field(default_factory=list)

    def by_model(self) -> dict[str, list[NoteResult]]:
        grouped: dict[str, list[NoteResult]] = {}
        for r in self.results:
            grouped.setdefault(r.model, []).append(r)
        return grouped


def run_note(
    spec: ModelSpec,
    note: Note,
    format_spec: FormatSpec,
    *,
    max_retries: int = 2,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> NoteResult:
    request = build_request(note, format_spec)
    model = spec.provider.model
    attempt = complete_with_retries(
        spec.provider, request, max_retries=max_retries, clock=clock, sleep=sleep
    )
    completion = attempt.completion
    if completion is None:
        return NoteResult(
            note.id, model, None, attempt.error, None, None, None, None, None, attempt.attempts
        )
    cost = spec.price.cost(completion) if spec.price else None
    # A cut-off or empty answer is a failure, not a summary: scoring it would give an
    # empty string perfect grounding.
    error = None
    if completion.truncated:
        error = f"truncated: hit max_tokens ({request.max_tokens})"
    elif not completion.text.strip():
        error = "empty response"
    scores = None if error else score_summary(completion.text, note, format_spec).as_dict()
    return NoteResult(
        note_id=note.id,
        model=model,
        summary=completion.text,
        error=error,
        latency_s=attempt.latency_s,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=cost,
        scores=scores,
        attempts=attempt.attempts,
    )


def run_eval(
    models: Sequence[ModelSpec],
    notes: Sequence[Note],
    format_spec: FormatSpec = DEFAULT_FORMAT,
    *,
    run_id: str | None = None,
    **run_note_kwargs,
) -> RunResult:
    now = datetime.now(UTC)
    run = RunResult(
        run_id=run_id or now.strftime("%Y%m%dT%H%M%SZ"),
        created_at=now.isoformat(timespec="seconds"),
        format_spec=format_spec,
        notes=[n.id for n in notes],
    )
    for spec in models:
        for note in notes:
            run.results.append(run_note(spec, note, format_spec, **run_note_kwargs))
    return run


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[index]


def summarize_model(results: list[NoteResult]) -> dict:
    ok = [r for r in results if r.scores is not None]

    def score(path: Callable[[dict], float | None]) -> float | None:
        return _mean([v for r in ok if (v := path(r.scores)) is not None])

    # Latency and cost count every call that returned, including truncated ones: the time
    # was spent and the tokens were billed.
    latencies = [r.latency_s for r in results if r.latency_s is not None]
    returned = [r for r in results if r.output_tokens is not None]
    costs = [r.cost_usd for r in returned if r.cost_usd is not None]
    return {
        "notes": len(results),
        "errors": len(results) - len(ok),
        "number_grounding": score(lambda s: s["number_grounding"]),
        "medication_grounding": score(lambda s: s["medication_grounding"]),
        "diagnosis_recall": score(lambda s: s["recall"]["diagnoses"]["score"]),
        "medication_recall": score(lambda s: s["recall"]["medications"]["score"]),
        "plan_recall": score(lambda s: s["recall"]["plan"]["score"]),
        "format_compliance": score(lambda s: float(s["format"]["compliant"])),
        "mean_words": score(lambda s: s["format"]["word_count"]),
        "latency_p50_s": _percentile(latencies, 50),
        "latency_p95_s": _percentile(latencies, 95),
        "cost_per_note_usd": _mean(costs) if costs and len(costs) == len(returned) else None,
        "total_cost_usd": sum(costs) if costs and len(costs) == len(returned) else None,
        **_judge_summary(ok),
    }


def _judge_summary(ok: list[NoteResult]) -> dict:
    judged = [r.judge["scores"] for r in ok if r.judge and r.judge.get("scores")]
    judge_errors = sum(1 for r in ok if r.judge and not r.judge.get("scores"))
    coverage = [s["plan_coverage"] for s in judged if s["plan_coverage"] is not None]
    judge_costs = [r.judge["cost_usd"] for r in ok if r.judge and r.judge.get("cost_usd")]
    return {
        "judged": len(judged),
        "judge_errors": judge_errors,
        "judge_faithful_rate": _mean([float(s["faithful"]) for s in judged]),
        "judge_claim_support": _mean([s["faithfulness"] for s in judged]),
        "judge_contradicted": sum(s["contradicted"] for s in judged) if judged else None,
        "judge_plan_coverage": _mean(coverage),
        "judge_cost_usd": sum(judge_costs) if judge_costs else None,
    }


def run_to_dict(run: RunResult) -> dict:
    return {
        "run_id": run.run_id,
        "created_at": run.created_at,
        "format_spec": asdict(run.format_spec),
        "notes": run.notes,
        "summary": {model: summarize_model(rs) for model, rs in run.by_model().items()},
        "results": [asdict(r) for r in run.results],
    }


_JUDGE_COLUMNS = [
    ("judge_faithful_rate", "Judge: faithful", "{:.3f}"),
    ("judge_claim_support", "Judge: claims supported", "{:.3f}"),
    ("judge_contradicted", "Judge: contradicted", "{}"),
    ("judge_plan_coverage", "Judge: plan coverage", "{:.3f}"),
]
_QUALITY_COLUMNS = [
    ("number_grounding", "Num grounding", "{:.3f}"),
    ("medication_grounding", "Med grounding", "{:.3f}"),
    ("diagnosis_recall", "Dx recall", "{:.3f}"),
    ("medication_recall", "Med recall", "{:.3f}"),
    ("plan_recall", "Plan recall*", "{:.3f}"),
    ("format_compliance", "Format ok", "{:.3f}"),
]
_OPS_COLUMNS = [
    ("mean_words", "Words", "{:.0f}"),
    ("latency_p50_s", "p50 s", "{:.2f}"),
    ("latency_p95_s", "p95 s", "{:.2f}"),
    ("cost_per_note_usd", "$/note", "{:.5f}"),
    ("total_cost_usd", "$ total", "{:.4f}"),
    ("errors", "Errors", "{}"),
]


def _table(summaries: dict, columns: list[tuple[str, str, str]]) -> list[str]:
    lines = [
        "| Model | " + " | ".join(label for _, label, _ in columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for model, summary in summaries.items():
        cells = [
            "n/a" if summary.get(key) is None else fmt.format(summary[key])
            for key, _, fmt in columns
        ]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return lines


def render_markdown(data: dict) -> str:
    summaries = data["summary"]
    judged = any(s.get("judged") for s in summaries.values())
    quality = (_JUDGE_COLUMNS if judged else []) + _QUALITY_COLUMNS
    lines = [
        f"# Run {data['run_id']}",
        "",
        f"{len(data['notes'])} notes. Created {data['created_at']}.",
        "",
        "## Quality",
        "",
        *_table(summaries, quality),
        "",
        "*Plan recall is exact string matching on annotated plan items and aliases, so it is "
        "a lower bound.",
        "",
    ]
    if judged:
        judge_models = sorted({r["judge"]["model"] for r in data["results"] if r.get("judge")})
        judge_cost = sum(s.get("judge_cost_usd") or 0 for s in summaries.values())
        errors = sum(s.get("judge_errors") or 0 for s in summaries.values())
        lines += [
            f"Judge: {', '.join(judge_models)}. Judge cost ${judge_cost:.4f}, "
            f'{errors} judge errors. "Faithful" means every claim was supported.',
            "",
        ]
    lines += ["## Cost and speed", "", *_table(summaries, _OPS_COLUMNS), ""]
    return "\n".join(lines)


def rescore(data: dict, notes: Sequence[Note]) -> dict:
    """Recompute scores for a saved run from its stored summaries. No API calls.

    Use after a metric or annotation change. Errors stay errors; latency and cost are kept.
    """
    by_id = {n.id: n for n in notes}
    saved = data["format_spec"]
    spec = FormatSpec(saved["max_words"], tuple(saved["required_headings"]))
    results = []
    for raw in data["results"]:
        result = NoteResult(**raw)
        if result.error is None and result.summary is not None:
            if result.note_id not in by_id:
                raise ValueError(f"note {result.note_id!r} is not in the dataset")
            result.scores = score_summary(result.summary, by_id[result.note_id], spec).as_dict()
        results.append(result)
    run = RunResult(data["run_id"], data["created_at"], spec, list(data["notes"]), results)
    return run_to_dict(run)


def write_results(run: RunResult, results_dir: Path | str = "results") -> Path:
    out = Path(results_dir) / run.run_id
    out.mkdir(parents=True, exist_ok=True)
    write_run_dict(run_to_dict(run), out)
    return out


def write_run_dict(data: dict, out: Path) -> None:
    (out / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render_markdown(data), encoding="utf-8")

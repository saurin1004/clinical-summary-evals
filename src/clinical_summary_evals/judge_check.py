"""Sanity check for the judge before any hand labels exist.

Each planted-error summary is a reference summary with one known error inserted (wrong
side, flipped negation, held vs continued, ...). The judge should call every planted
summary unfaithful and every clean reference faithful. This measures recall on known
errors and the false-alarm rate on clean text. It does not replace calibration against
hand labels on real model outputs.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from clinical_summary_evals.dataset import DEFAULT_DATASET, Note
from clinical_summary_evals.judge import JudgeSpec, judge_summary
from clinical_summary_evals.metrics import score_summary

DEFAULT_PLANTED = DEFAULT_DATASET.parent / "planted_errors.jsonl"


def load_planted(path: Path | str = DEFAULT_PLANTED) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_cases(notes: Sequence[Note], planted: Sequence[dict]) -> list[dict]:
    """One clean case per planted note (its reference summary) plus the planted case."""
    by_id = {n.id: n for n in notes}
    cases = []
    for p in planted:
        note = by_id[p["note_id"]]
        cases.append(
            {
                "note_id": note.id,
                "kind": "clean",
                "error_type": None,
                "summary": note.reference.text,
            }
        )
        cases.append(
            {
                "note_id": note.id,
                "kind": "planted",
                "error_type": p["error_type"],
                "description": p["description"],
                "summary": p["summary"],
            }
        )
    return cases


def run_check(spec: JudgeSpec, notes: Sequence[Note], cases: list[dict], **retry_kwargs) -> dict:
    by_id = {n.id: n for n in notes}
    for case in cases:
        note = by_id[case["note_id"]]
        det = score_summary(case["summary"], note)
        case["deterministic_flag"] = bool(det.ungrounded_numbers or det.ungrounded_medications)
        case["judge"] = judge_summary(spec, note, case["summary"], **retry_kwargs)
    return summarize_check(cases, spec.provider.model)


def summarize_check(cases: list[dict], judge_model: str) -> dict:
    def flagged(case: dict) -> bool | None:
        scores = case["judge"].get("scores")
        return None if scores is None else not scores["faithful"]

    planted = [c for c in cases if c["kind"] == "planted"]
    clean = [c for c in cases if c["kind"] == "clean"]
    planted_ok = [c for c in planted if flagged(c) is not None]
    clean_ok = [c for c in clean if flagged(c) is not None]
    costs = [c["judge"].get("cost_usd") or 0 for c in cases]
    return {
        "judge_model": judge_model,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "planted": len(planted),
        "clean": len(clean),
        "judge_errors": len(cases) - len(planted_ok) - len(clean_ok),
        "judge_caught": sum(1 for c in planted_ok if flagged(c)),
        "judge_false_alarms": sum(1 for c in clean_ok if flagged(c)),
        "deterministic_caught": sum(1 for c in planted if c["deterministic_flag"]),
        "deterministic_false_alarms": sum(1 for c in clean if c["deterministic_flag"]),
        "judge_cost_usd": sum(costs),
        "cases": cases,
    }


def render_check(result: dict) -> str:
    lines = [
        f"# Judge check: {result['judge_model']}",
        "",
        f"{result['planted']} planted-error summaries, {result['clean']} clean reference "
        f"summaries. Created {result['created_at']}.",
        "",
        "| Checker | Planted errors caught | False alarms on clean |",
        "|---|---|---|",
        f"| LLM judge | {result['judge_caught']}/{result['planted']} | "
        f"{result['judge_false_alarms']}/{result['clean']} |",
        f"| Number + medication grounding | {result['deterministic_caught']}/{result['planted']} | "
        f"{result['deterministic_false_alarms']}/{result['clean']} |",
        "",
        f"Judge errors: {result['judge_errors']}. Judge cost: ${result['judge_cost_usd']:.4f}.",
        "",
        "| Note | Case | Error type | Judge flagged | Grounding flagged | Judge's flagged claims |",
        "|---|---|---|---|---|---|",
    ]
    for c in result["cases"]:
        scores = c["judge"].get("scores")
        judge_flag = "error" if scores is None else ("yes" if not scores["faithful"] else "no")
        claims = (
            ""
            if scores is None
            else "; ".join(f"{f['label']}: {f['claim']}" for f in scores["flagged"])
        )
        claims = claims.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {c['note_id']} | {c['kind']} | {c['error_type'] or ''} | {judge_flag} | "
            f"{'yes' if c['deterministic_flag'] else 'no'} | {claims} |"
        )
    return "\n".join(lines) + "\n"

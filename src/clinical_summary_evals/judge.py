"""LLM judge: claim-level faithfulness and plan coverage.

The judge splits a summary into atomic claims and labels each one against the note:
supported, unsupported (not in the note) or contradicted (the note says otherwise). It
also marks each annotated plan item as covered or not, which string matching does badly
because plans are paraphrased.

The judge's verdicts are only trusted once they agree with hand labels (see spec,
"Judge calibration"). Use a judge from a vendor that is not in the comparison, so it
does not grade its own family's outputs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from clinical_summary_evals.dataset import Note
from clinical_summary_evals.providers import (
    CompletionRequest,
    Price,
    Provider,
    complete_with_retries,
)

JUDGE_SYSTEM = """You check clinical note summaries for faithfulness. You are strict and \
literal. You never use outside medical knowledge to fill gaps: a claim must be stated in \
the note, or be a direct restatement of it, to count as supported."""

JUDGE_PROMPT = """Compare the summary with the clinical note.

1. Split the summary into atomic claims: one fact each (a diagnosis, a medication with its \
dose and frequency, a lab value, a plan step, a negation such as "no fever"). Cover every \
statement in the summary.
2. Label each claim:
   - "supported": the note states it, or it is a direct restatement (standard abbreviations \
and equivalent wording are fine, e.g. "HFrEF" for "heart failure with reduced ejection \
fraction").
   - "unsupported": the note does not state it. Clinical inferences that go beyond the note \
count as unsupported.
   - "contradicted": the note states something incompatible (wrong side, dose, frequency, \
direction of change, status such as held vs continued, negation flipped).
   For unsupported and contradicted claims, quote the relevant note text in "evidence" \
(empty if there is none).
3. For each numbered plan item below, say whether the summary covers it, in any wording.

Plan items:
{plan_items}

<note>
{note}
</note>

<summary>
{summary}
</summary>

Answer with JSON only."""

Label = Literal["supported", "unsupported", "contradicted"]

JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["claims", "plan_items"],
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["claim", "label", "evidence"],
                "properties": {
                    "claim": {"type": "string"},
                    "label": {
                        "type": "string",
                        "enum": ["supported", "unsupported", "contradicted"],
                    },
                    "evidence": {"type": "string"},
                },
            },
        },
        "plan_items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["item", "covered"],
                "properties": {"item": {"type": "integer"}, "covered": {"type": "boolean"}},
            },
        },
    },
}


class Claim(BaseModel):
    model_config = ConfigDict(extra="ignore")
    claim: str
    label: Label
    evidence: str = ""


class PlanItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    item: int
    covered: bool


class Verdict(BaseModel):
    model_config = ConfigDict(extra="ignore")
    claims: list[Claim]
    plan_items: list[PlanItem]


class JudgeParseError(ValueError):
    pass


def build_judge_request(note: Note, summary: str) -> CompletionRequest:
    plan = note.key_facts.plan
    plan_items = "\n".join(f"{i}. {p.text}" for i, p in enumerate(plan, start=1)) or "(none)"
    prompt = JUDGE_PROMPT.format(plan_items=plan_items, note=note.text, summary=summary)
    return CompletionRequest(
        system=JUDGE_SYSTEM,
        prompt=prompt,
        note_id=note.id,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "verdict", "strict": True, "schema": JUDGE_SCHEMA},
        },
    )


def parse_verdict(text: str, note: Note) -> Verdict:
    """Parse the judge's JSON. Tolerates a ```json fence; checks plan item numbers."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text)
    try:
        verdict = Verdict.model_validate(json.loads(cleaned))
    except (json.JSONDecodeError, ValidationError) as e:
        raise JudgeParseError(f"judge output is not a valid verdict: {e}") from e
    expected = set(range(1, len(note.key_facts.plan) + 1))
    got = [p.item for p in verdict.plan_items]
    if set(got) != expected or len(got) != len(expected):
        raise JudgeParseError(f"plan items {sorted(got)} do not match 1..{len(expected)}")
    if not verdict.claims:
        raise JudgeParseError("judge returned no claims")
    return verdict


def score_verdict(verdict: Verdict, note: Note) -> dict:
    labels = [c.label for c in verdict.claims]
    n = len(labels)
    plan = note.key_facts.plan
    covered = {p.item for p in verdict.plan_items if p.covered}
    return {
        "claims": n,
        "supported": labels.count("supported"),
        "unsupported": labels.count("unsupported"),
        "contradicted": labels.count("contradicted"),
        "faithfulness": labels.count("supported") / n,
        "faithful": labels.count("supported") == n,
        "plan_coverage": len(covered) / len(plan) if plan else None,
        "plan_missed": [p.text for i, p in enumerate(plan, start=1) if i not in covered],
        "flagged": [c.model_dump() for c in verdict.claims if c.label != "supported"],
    }


@dataclass
class JudgeSpec:
    provider: Provider
    price: Price | None = None


def judge_summary(spec: JudgeSpec, note: Note, summary: str, **retry_kwargs) -> dict:
    """Returns a dict stored as NoteResult.judge: scores, or an error, plus cost and tokens."""
    request = build_judge_request(note, summary)
    attempt = complete_with_retries(spec.provider, request, **retry_kwargs)
    out: dict = {"model": spec.provider.model, "error": attempt.error, "attempts": attempt.attempts}
    completion = attempt.completion
    if completion is None:
        return out
    out["input_tokens"] = completion.input_tokens
    out["output_tokens"] = completion.output_tokens
    out["cost_usd"] = spec.price.cost(completion) if spec.price else None
    out["latency_s"] = attempt.latency_s
    if completion.truncated:
        out["error"] = f"truncated: hit max_tokens ({request.max_tokens})"
        return out
    try:
        out["scores"] = score_verdict(parse_verdict(completion.text, note), note)
    except JudgeParseError as e:
        out["error"] = str(e)
        out["raw"] = completion.text[:2000]
    return out


def judge_run(
    data: dict,
    notes: Sequence[Note],
    spec: JudgeSpec,
    *,
    models: Sequence[str] | None = None,
    overwrite: bool = False,
    **retry_kwargs,
) -> int:
    """Judge every successful summary in a saved run, in place. Returns the number judged.

    Summaries already judged by the same judge model are skipped unless `overwrite`.
    """
    by_id = {n.id: n for n in notes}
    pending = pending_judgements(data, spec.provider.model, models, overwrite)
    for result in pending:
        note = by_id.get(result["note_id"])
        if note is None:
            raise ValueError(f"note {result['note_id']!r} is not in the dataset")
    for result in pending:
        note = by_id[result["note_id"]]
        result["judge"] = judge_summary(spec, note, result["summary"], **retry_kwargs)
    return len(pending)


def pending_judgements(
    data: dict, judge_model: str, models: Sequence[str] | None = None, overwrite: bool = False
) -> list[dict]:
    """Results that `judge_run` would send to the judge."""
    pending = []
    for result in data["results"]:
        if result.get("error") or not result.get("summary"):
            continue
        if models and result["model"] not in models:
            continue
        existing = result.get("judge")
        done = existing and existing.get("model") == judge_model and existing.get("scores")
        if done and not overwrite:
            continue
        pending.append(result)
    return pending

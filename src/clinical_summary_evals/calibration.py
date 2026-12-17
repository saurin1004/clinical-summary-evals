"""Judge calibration: compare the LLM judge's faithfulness verdicts with hand labels.

Labeling is blind: the labeler sees the note and a summary, but not which model wrote it
or what the judge said, and items come in a shuffled order. Labels are stored as JSONL,
one line per decision; a later line for the same item replaces an earlier one, so an
item can be relabeled by labeling it again.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from clinical_summary_evals.dataset import Note

DEFAULT_LABELS_DIR = Path(__file__).resolve().parents[2] / "labels"


def item_id(result: dict) -> str:
    return f"{result['note_id']}::{result['model']}"


def label_items(data: dict) -> list[dict]:
    """Summaries that can be labeled: every result that produced a summary without error."""
    return [r for r in data["results"] if not r.get("error") and r.get("summary")]


def load_labels(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    labels: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("faithful"), bool):
                raise ValueError(f"{path}:{lineno}: 'faithful' must be true or false")
            labels[record["id"]] = record
    return labels


def append_label(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def labeling_session(
    data: dict,
    notes: Sequence[Note],
    labels_path: Path,
    *,
    labeler: str | None = None,
    seed: int = 0,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], None] = print,
) -> int:
    """Ask for a label on every unlabeled summary. Returns how many were labeled."""
    input_fn = input_fn or input
    by_id = {n.id: n for n in notes}
    done = load_labels(labels_path)
    todo = [r for r in label_items(data) if item_id(r) not in done]
    random.Random(seed).shuffle(todo)
    total = len(label_items(data))
    labeled = 0
    print_fn(
        f"{len(done)} of {total} labeled. A summary is faithful if every statement in it is "
        "supported by the note. Model names and judge verdicts are hidden."
    )
    for index, result in enumerate(todo, start=1):
        note = by_id[result["note_id"]]
        print_fn(f"\n{'=' * 72}\n[{len(done) + index}/{total}] Note {note.id}\n{'=' * 72}")
        print_fn(note.text)
        print_fn(f"\n{'-' * 30} SUMMARY {'-' * 33}\n{result['summary']}\n{'-' * 72}")
        while True:
            answer = input_fn("Faithful? [y]es / [n]o / [s]kip / [q]uit: ").strip().lower()
            if answer in {"y", "n", "s", "q"}:
                break
        if answer == "q":
            break
        if answer == "s":
            continue
        comment = ""
        if answer == "n":
            comment = input_fn("What is unsupported or wrong? (optional): ").strip()
        record = {
            "id": item_id(result),
            "note_id": result["note_id"],
            "model": result["model"],
            "faithful": answer == "y",
            "comment": comment,
            "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if labeler:
            record["labeler"] = labeler
        append_label(labels_path, record)
        labeled += 1
    print_fn(f"\nLabeled {labeled} this session. Labels: {labels_path}")
    return labeled


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> float | None:
    """Cohen's kappa for two raters with binary labels. None when chance agreement is 1
    (both raters gave one class to every item), where kappa is undefined."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    a_true = sum(a for a, _ in pairs) / n
    b_true = sum(b for _, b in pairs) / n
    expected = a_true * b_true + (1 - a_true) * (1 - b_true)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def calibrate(data: dict, labels: dict[str, dict]) -> dict:
    """Agreement between judge and hand labels on items that have both.

    The positive class is "unfaithful", the error the judge is meant to find: precision is
    the share of judge flags the human agrees with, recall the share of human-found
    problems the judge flagged.
    """
    rows = []
    for result in label_items(data):
        label = labels.get(item_id(result))
        scores = (result.get("judge") or {}).get("scores")
        if label is None or scores is None:
            continue
        rows.append(
            {
                "id": item_id(result),
                "note_id": result["note_id"],
                "model": result["model"],
                "human_unfaithful": not label["faithful"],
                "judge_unfaithful": not scores["faithful"],
                "comment": label.get("comment", ""),
                "judge_flagged": scores["flagged"],
            }
        )
    tp = sum(r["human_unfaithful"] and r["judge_unfaithful"] for r in rows)
    fp = sum(not r["human_unfaithful"] and r["judge_unfaithful"] for r in rows)
    fn = sum(r["human_unfaithful"] and not r["judge_unfaithful"] for r in rows)
    tn = sum(not r["human_unfaithful"] and not r["judge_unfaithful"] for r in rows)
    pairs = [(r["human_unfaithful"], r["judge_unfaithful"]) for r in rows]
    return {
        "run_id": data["run_id"],
        "judge_models": sorted({r["judge"]["model"] for r in label_items(data) if r.get("judge")}),
        "labelable": len(label_items(data)),
        "labeled": sum(item_id(r) in labels for r in label_items(data)),
        "compared": len(rows),
        "confusion": {
            "both_unfaithful": tp,
            "judge_only": fp,
            "human_only": fn,
            "both_faithful": tn,
        },
        "agreement": _ratio(tp + tn, len(rows)),
        "kappa": cohen_kappa(pairs),
        "judge_precision": _ratio(tp, tp + fp),
        "judge_recall": _ratio(tp, tp + fn),
        "human_unfaithful_rate": _ratio(tp + fn, len(rows)),
        "judge_unfaithful_rate": _ratio(tp + fp, len(rows)),
        "disagreements": [r for r in rows if r["human_unfaithful"] != r["judge_unfaithful"]],
    }


def _fmt(value: float | None, pattern: str = "{:.3f}") -> str:
    return "n/a" if value is None else pattern.format(value)


def render_calibration(result: dict) -> str:
    c = result["confusion"]
    lines = [
        f"# Judge calibration: run {result['run_id']}",
        "",
        f"Judge: {', '.join(result['judge_models']) or 'none'}. "
        f"{result['compared']} summaries have both a hand label and a judge verdict "
        f"({result['labeled']} of {result['labelable']} labeled).",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Agreement | {_fmt(result['agreement'])} |",
        f"| Cohen's kappa | {_fmt(result['kappa'])} |",
        f"| Judge precision (flags the human agrees with) | {_fmt(result['judge_precision'])} |",
        f"| Judge recall (human-found problems the judge flagged) | "
        f"{_fmt(result['judge_recall'])} |",
        f"| Unfaithful rate, human | {_fmt(result['human_unfaithful_rate'])} |",
        f"| Unfaithful rate, judge | {_fmt(result['judge_unfaithful_rate'])} |",
        "",
        "| | Human: unfaithful | Human: faithful |",
        "|---|---|---|",
        f"| Judge: unfaithful | {c['both_unfaithful']} | {c['judge_only']} |",
        f"| Judge: faithful | {c['human_only']} | {c['both_faithful']} |",
        "",
    ]
    if result["disagreements"]:
        lines += [
            "## Disagreements",
            "",
            "| Note | Model | Human | Judge | Human comment | Judge's flagged claims |",
            "|---|---|---|---|---|---|",
        ]
        for r in result["disagreements"]:
            flagged = "; ".join(f"{f['label']}: {f['claim']}" for f in r["judge_flagged"])
            cells = [
                r["note_id"],
                r["model"],
                "unfaithful" if r["human_unfaithful"] else "faithful",
                "unfaithful" if r["judge_unfaithful"] else "faithful",
                r["comment"],
                flagged,
            ]
            cells = [str(x).replace("|", "/").replace("\n", " ") for x in cells]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)

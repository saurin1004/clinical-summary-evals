"""Deterministic metrics: no model calls, same answer every run.

- number grounding: numbers in the summary (with their unit, if any) appear in the note
- medication grounding: medications named in the summary appear in the note
- key-fact recall: annotated diagnoses, medications and plan items mentioned in the summary
- format: word limit and required section headings
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

from clinical_summary_evals.dataset import Note

# Longest first so "mg/dL" wins over "mg" and "mL/h" over "mL".
_UNITS = [
    "mg/kg/day", "mL/kg/h", "pg/mL", "mg/dL", "g/dL", "mg/g", "mL/h", "L/day", "g/day",
    "mcg", "µg", "mg", "kg", "g", "mL", "L", "units", "unit", "mEq", "mmol",
    "puffs", "puff", "%", "C", "cm", "mm",
    "minutes", "minute", "hours", "hour", "days", "day", "weeks", "week", "months", "month",
]  # fmt: skip
_UNIT_ALIASES = {"µg": "mcg", "units": "unit", "puffs": "puff", "minutes": "minute",
                 "hours": "hour", "days": "day", "weeks": "week", "months": "month"}  # fmt: skip
_UNIT_RE = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
_NUMBER_RE = re.compile(
    r"(?<![\w.])"  # not part of a word like "D3" or "CHA2DS2"
    r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s?(" + _UNIT_RE + r")(?![A-Za-z]))?"
    r"(?![A-Za-z\d])"
)


@dataclass(frozen=True)
class NumberMention:
    value: float
    unit: str | None
    raw: str


def _normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    unit = _UNIT_ALIASES.get(unit, unit)
    return unit if unit in ("C", "L") else unit.lower()


def extract_numbers(text: str) -> list[NumberMention]:
    """Numbers with an optional trailing unit. "24/26 mg" and "48-72 hours" yield two numbers."""
    mentions = []
    for m in _NUMBER_RE.finditer(text):
        value = float(m.group(1).replace(",", ""))
        mentions.append(NumberMention(value, _normalize_unit(m.group(2)), m.group(0)))
    return mentions


def number_grounding(summary: str, source: str) -> tuple[float, list[str]]:
    """Share of summary numbers found in the source.

    A summary number with a unit is grounded if the source has the same value with the same
    unit, or the same value with no unit ("hemoglobin 8.9" supports "8.9 g/dL"). It is not
    grounded if the source only has the value with a different unit ("40 mg" does not support
    "40 mcg"). Unit conversions are not attempted: "1000 mg" against "1 g" is ungrounded.
    Returns (score, ungrounded mentions). Score is 1.0 when the summary has no numbers.
    """
    source_mentions = extract_numbers(source)
    values = {m.value for m in source_mentions}
    pairs = {(m.value, m.unit) for m in source_mentions}
    mentions = extract_numbers(summary)
    ungrounded = [
        m.raw
        for m in mentions
        if not (
            (m.value, m.unit) in pairs
            or (m.unit is None and m.value in values)
            or (m.value, None) in pairs
        )
    ]
    if not mentions:
        return 1.0, []
    return 1 - len(ungrounded) / len(mentions), ungrounded


def _normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"(?<=[a-z])\s*/\s*(?=[a-z])", "-", text)  # sacubitril/valsartan
    return re.sub(r"\s+", " ", text)


def _contains(text: str, phrase: str) -> bool:
    phrase = _normalize_text(phrase).strip()
    return re.search(r"(?<![\w-])" + re.escape(phrase) + r"(?![\w-])", text) is not None


@cache
def drug_lexicon() -> dict[str, str]:
    """Map every known medication name (generic or brand, lowercase) to its generic name."""
    lexicon: dict[str, str] = {}
    raw = files("clinical_summary_evals").joinpath("drug_names.txt").read_text(encoding="utf-8")
    for line in raw.splitlines():
        line = line.strip().lower()
        if not line or line.startswith("#"):
            continue
        name, _, generic = line.partition("=")
        lexicon[name.strip()] = (generic or name).strip()
    return lexicon


def find_medications(text: str, extra_names: dict[str, str] | None = None) -> list[str]:
    """Medication names found in text, longest match first, as they appear in the lexicon."""
    lexicon = {**drug_lexicon(), **(extra_names or {})}
    names = sorted(lexicon, key=len, reverse=True)
    remaining = _normalize_text(text)
    found = []
    for name in names:
        pattern = r"(?<![\w-])" + re.escape(name) + r"(?![\w-])"
        if re.search(pattern, remaining):
            found.append(name)
            remaining = re.sub(pattern, " ", remaining)
    return found


def medication_grounding(summary: str, note: Note) -> tuple[float, list[str]]:
    """Share of medications named in the summary that the note supports.

    A summary name counts as grounded if it, its generic, or any annotated alias of the same
    drug appears in the note. Returns (score, ungrounded names); 1.0 if no medications named.
    """
    lexicon = drug_lexicon()
    extra: dict[str, str] = {}
    for med in note.key_facts.medications:
        canonical = lexicon.get(med.name.lower(), med.name.lower())
        for name in med.names:
            extra.setdefault(name.lower(), canonical)
    canonical_of = {**lexicon, **extra}

    source = _normalize_text(note.text)
    names_by_generic: dict[str, set[str]] = {}
    for name, generic in canonical_of.items():
        names_by_generic.setdefault(generic, set()).add(name)

    mentioned = find_medications(summary, extra)
    ungrounded = []
    for name in mentioned:
        generic = canonical_of[name]
        candidates = {name, generic} | names_by_generic.get(generic, set())
        if not any(_contains(source, c) for c in candidates):
            ungrounded.append(name)
    if not mentioned:
        return 1.0, []
    return 1 - len(ungrounded) / len(mentioned), ungrounded


@dataclass(frozen=True)
class Recall:
    found: int
    total: int
    missed: tuple[str, ...]

    @property
    def score(self) -> float | None:
        return self.found / self.total if self.total else None


def _recall(summary: str, items: list[tuple[str, tuple[str, ...]]]) -> Recall:
    text = _normalize_text(summary)
    missed = [label for label, names in items if not any(_contains(text, n) for n in names)]
    return Recall(len(items) - len(missed), len(items), tuple(missed))


def key_fact_recall(summary: str, note: Note) -> dict[str, Recall]:
    """Mentions of annotated facts by name or alias.

    Plan items are often paraphrased, so plan recall here is a lower bound; the LLM judge
    scores plan coverage properly.
    """
    kf = note.key_facts
    return {
        "diagnoses": _recall(summary, [(d.text, d.names) for d in kf.diagnoses]),
        "medications": _recall(summary, [(m.name, m.names) for m in kf.medications]),
        "plan": _recall(summary, [(p.text, p.names) for p in kf.plan]),
    }


@dataclass(frozen=True)
class FormatSpec:
    max_words: int = 150
    required_headings: tuple[str, ...] = ("Diagnoses", "Medications", "Plan")


DEFAULT_FORMAT = FormatSpec()


@dataclass(frozen=True)
class FormatResult:
    word_count: int
    within_limit: bool
    missing_headings: tuple[str, ...]

    @property
    def compliant(self) -> bool:
        return self.within_limit and not self.missing_headings


def check_format(summary: str, spec: FormatSpec = DEFAULT_FORMAT) -> FormatResult:
    """A heading counts as "Plan:", "**Plan:**", "**Plan**:" or a markdown "## Plan" line."""
    words = len(summary.split())
    missing = tuple(
        h
        for h in spec.required_headings
        if not re.search(
            r"^\s*(?:\*\*\s*" + re.escape(h) + r"\s*:?\s*\*\*\s*:?|" + re.escape(h) + r"\s*:"
            r"|#+\s*" + re.escape(h) + r"\s*$)",
            summary,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    )
    return FormatResult(words, words <= spec.max_words, missing)


@dataclass(frozen=True)
class DeterministicScores:
    number_grounding: float
    ungrounded_numbers: list[str]
    medication_grounding: float
    ungrounded_medications: list[str]
    recall: dict[str, Recall]
    format: FormatResult

    def as_dict(self) -> dict:
        return {
            "number_grounding": self.number_grounding,
            "ungrounded_numbers": self.ungrounded_numbers,
            "medication_grounding": self.medication_grounding,
            "ungrounded_medications": self.ungrounded_medications,
            "recall": {
                k: {"score": r.score, "found": r.found, "total": r.total, "missed": list(r.missed)}
                for k, r in self.recall.items()
            },
            "format": {
                "word_count": self.format.word_count,
                "within_limit": self.format.within_limit,
                "missing_headings": list(self.format.missing_headings),
                "compliant": self.format.compliant,
            },
        }


def score_summary(
    summary: str, note: Note, spec: FormatSpec = DEFAULT_FORMAT
) -> DeterministicScores:
    num_score, bad_numbers = number_grounding(summary, note.text)
    med_score, bad_meds = medication_grounding(summary, note)
    return DeterministicScores(
        number_grounding=num_score,
        ungrounded_numbers=bad_numbers,
        medication_grounding=med_score,
        ungrounded_medications=bad_meds,
        recall=key_fact_recall(summary, note),
        format=check_format(summary, spec),
    )

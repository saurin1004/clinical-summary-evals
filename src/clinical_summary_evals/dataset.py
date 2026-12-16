"""Clinical note dataset: schema and JSONL loader.

Each line of a dataset file is one note with hand-annotated key facts and a
reference summary. Only synthetic or public notes belong here.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "datasets" / "synthetic_v1" / "notes.jsonl"

NoteType = Literal["discharge", "progress", "consult", "ed", "clinic"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Fact(_Strict):
    """A diagnosis or plan item. `aliases` are other strings that count as a mention."""

    text: str = Field(min_length=1)
    aliases: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return (self.text, *self.aliases)


class Medication(_Strict):
    name: str = Field(min_length=1)
    dose: str | None = None
    route: str | None = None
    frequency: str | None = None
    aliases: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


class KeyFacts(_Strict):
    diagnoses: tuple[Fact, ...] = Field(min_length=1)
    medications: tuple[Medication, ...] = ()
    plan: tuple[Fact, ...] = ()


class ReferenceSummary(_Strict):
    text: str = Field(min_length=1)
    reviewed: bool = False


class Note(_Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    source: Literal["synthetic", "mtsamples"]
    specialty: str = Field(min_length=1)
    note_type: NoteType
    text: str = Field(min_length=50)
    key_facts: KeyFacts
    reference: ReferenceSummary

    @field_validator("key_facts")
    @classmethod
    def _medications_appear_in_note(cls, key_facts: KeyFacts, info) -> KeyFacts:
        text = (info.data.get("text") or "").lower()
        if not text:
            return key_facts
        for med in key_facts.medications:
            if not any(name.lower() in text for name in med.names):
                raise ValueError(f"medication {med.name!r} is not mentioned in the note text")
        return key_facts


class DatasetError(ValueError):
    pass


def parse_notes(lines: Iterable[str], origin: str = "<input>") -> list[Note]:
    notes: list[Note] = []
    seen: set[str] = set()
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            note = Note.model_validate(json.loads(line))
        except json.JSONDecodeError as e:
            raise DatasetError(f"{origin}:{lineno}: invalid JSON: {e.msg}") from e
        except ValidationError as e:
            raise DatasetError(f"{origin}:{lineno}: {e}") from e
        if note.id in seen:
            raise DatasetError(f"{origin}:{lineno}: duplicate note id {note.id!r}")
        seen.add(note.id)
        notes.append(note)
    if not notes:
        raise DatasetError(f"{origin}: no notes found")
    return notes


def load_notes(path: Path | str = DEFAULT_DATASET) -> list[Note]:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        return parse_notes(f, origin=str(path))

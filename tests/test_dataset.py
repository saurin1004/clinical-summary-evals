import json

import pytest

from clinical_summary_evals.dataset import DatasetError, load_notes, parse_notes


def make_record(**overrides):
    record = {
        "id": "n1",
        "source": "synthetic",
        "specialty": "cardiology",
        "note_type": "discharge",
        "text": "Patient with heart failure discharged on furosemide 40 mg PO daily. Follow up in 2 weeks.",
        "key_facts": {
            "diagnoses": [{"text": "heart failure", "aliases": ["HF"]}],
            "medications": [{"name": "furosemide", "dose": "40 mg", "aliases": ["Lasix"]}],
            "plan": [{"text": "follow up in 2 weeks"}],
        },
        "reference": {"text": "Heart failure. Furosemide 40 mg daily. Follow up in 2 weeks."},
    }
    record.update(overrides)
    return json.dumps(record)


def test_parses_valid_record():
    [note] = parse_notes([make_record()])
    assert note.id == "n1"
    assert note.key_facts.medications[0].names == ("furosemide", "Lasix")
    assert note.reference.reviewed is False


def test_skips_blank_lines():
    assert len(parse_notes(["", make_record(), "   "])) == 1


def test_rejects_duplicate_ids():
    with pytest.raises(DatasetError, match="duplicate note id"):
        parse_notes([make_record(), make_record()])


def test_rejects_invalid_json_with_line_number():
    with pytest.raises(DatasetError, match=r"<input>:2: invalid JSON"):
        parse_notes([make_record(), "{not json"])


def test_rejects_unknown_fields():
    with pytest.raises(DatasetError, match="patient_name"):
        parse_notes([make_record(patient_name="x")])


def test_rejects_unknown_source():
    with pytest.raises(DatasetError):
        parse_notes([make_record(source="hospital_export")])


def test_rejects_note_without_diagnoses():
    record = json.loads(make_record())
    record["key_facts"]["diagnoses"] = []
    with pytest.raises(DatasetError):
        parse_notes([json.dumps(record)])


def test_rejects_medication_missing_from_note_text():
    record = json.loads(make_record())
    record["key_facts"]["medications"].append({"name": "warfarin"})
    with pytest.raises(DatasetError, match="warfarin"):
        parse_notes([json.dumps(record)])


def test_rejects_empty_input():
    with pytest.raises(DatasetError, match="no notes"):
        parse_notes([])


def test_bundled_dataset_loads():
    notes = load_notes()
    assert len(notes) >= 10
    assert all(n.source == "synthetic" for n in notes)
    assert len({n.id for n in notes}) == len(notes)

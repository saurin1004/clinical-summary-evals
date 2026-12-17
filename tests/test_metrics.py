import json

import pytest

from clinical_summary_evals.dataset import load_notes, parse_notes
from clinical_summary_evals.metrics import (
    FormatSpec,
    check_format,
    extract_numbers,
    find_medications,
    key_fact_recall,
    medication_grounding,
    number_grounding,
    score_summary,
)

NOTE_TEXT = (
    "Heart failure with EF 30%. BNP 1,840 pg/mL. Creatinine 1.6 mg/dL. "
    "Discharged on furosemide 40 mg PO daily and sacubitril-valsartan 24/26 mg twice daily. "
    "Daily weights. Cardiology follow-up in 2 weeks. Vitamin D3 800 units daily."
)


@pytest.fixture
def note():
    record = {
        "id": "n1",
        "source": "synthetic",
        "specialty": "cardiology",
        "note_type": "discharge",
        "text": NOTE_TEXT,
        "key_facts": {
            "diagnoses": [{"text": "heart failure", "aliases": ["HFrEF"]}],
            "medications": [
                {"name": "furosemide", "dose": "40 mg", "aliases": ["Lasix"]},
                {"name": "sacubitril-valsartan", "dose": "24/26 mg"},
            ],
            "plan": [{"text": "daily weights"}, {"text": "cardiology follow-up in 2 weeks"}],
        },
        "reference": {"text": "x"},
    }
    return parse_notes([json.dumps(record)])[0]


def values(text):
    return [(m.value, m.unit) for m in extract_numbers(text)]


def test_extract_numbers_with_units_and_separators():
    assert values("BNP 1,840 pg/mL, Cr 1.6 mg/dL, EF 30%") == [
        (1840.0, "pg/ml"),
        (1.6, "mg/dl"),
        (30.0, "%"),
    ]


def test_extract_numbers_splits_ratios_and_ranges():
    assert values("24/26 mg and 48-72 hours") == [
        (24.0, None),
        (26.0, "mg"),
        (48.0, None),
        (72.0, "hour"),
    ]


def test_extract_numbers_ignores_digits_inside_words():
    assert values("vitamin D3, CHA2DS2-VASc, H2 blocker") == []


def test_extract_numbers_accepts_unit_without_space():
    assert values("40mg") == [(40.0, "mg")]


def test_number_grounding_all_supported():
    assert number_grounding("Furosemide 40 mg, BNP 1840 pg/mL, EF 30%.", NOTE_TEXT) == (1.0, [])


def test_number_grounding_flags_changed_dose():
    score, bad = number_grounding("Furosemide 80 mg daily, EF 30%.", NOTE_TEXT)
    assert score == 0.5
    assert bad == ["80 mg"]


def test_number_grounding_requires_matching_unit():
    # 40 appears in the note, but as mg, not mcg
    assert number_grounding("Furosemide 40 mcg", NOTE_TEXT) == (0.0, ["40 mcg"])


def test_number_grounding_bare_number_matches_any_unit():
    assert number_grounding("EF 30", NOTE_TEXT) == (1.0, [])


def test_number_grounding_no_numbers_scores_one():
    assert number_grounding("No numbers here.", NOTE_TEXT) == (1.0, [])


def test_find_medications_prefers_longest_name():
    assert find_medications("metoprolol succinate 50 mg") == ["metoprolol succinate"]
    assert find_medications("amoxicillin-clavulanate") == ["amoxicillin-clavulanate"]


def test_find_medications_normalizes_slash_combos_and_case():
    assert find_medications("Sacubitril/Valsartan") == ["sacubitril-valsartan"]


def test_medication_grounding_accepts_brand_for_generic(note):
    assert medication_grounding("Lasix 40 mg daily", note) == (1.0, [])


def test_medication_grounding_flags_invented_drug(note):
    score, bad = medication_grounding("Furosemide and spironolactone 25 mg", note)
    assert score == 0.5
    assert bad == ["spironolactone"]


def test_medication_grounding_no_meds_scores_one(note):
    assert medication_grounding("Daily weights.", note) == (1.0, [])


def test_key_fact_recall_uses_aliases(note):
    recall = key_fact_recall("HFrEF. Lasix 40 mg. Daily weights.", note)
    assert recall["diagnoses"].score == 1.0
    assert recall["medications"].found == 1
    assert recall["medications"].missed == ("sacubitril-valsartan",)
    assert recall["plan"].missed == ("cardiology follow-up in 2 weeks",)


def test_key_fact_recall_matches_whole_words_only(note):
    recall = key_fact_recall("No heart failures here", note)
    assert recall["diagnoses"].score == 0.0


def test_format_compliant():
    summary = "Diagnoses: HF\n**Medications:** furosemide\n## Plan\nweigh daily"
    result = check_format(summary)
    assert result.compliant
    assert result.word_count == 8


def test_format_missing_heading_and_too_long():
    result = check_format("Diagnoses: " + "word " * 20, FormatSpec(max_words=10))
    assert not result.within_limit
    assert result.missing_headings == ("Medications", "Plan")
    assert not result.compliant


def test_format_heading_must_start_a_line():
    assert check_format("The plan: rest").missing_headings == ("Diagnoses", "Medications", "Plan")


def test_score_summary_as_dict_round_trips_to_json(note):
    scores = score_summary(
        "Diagnoses: HF\nMedications: furosemide 80 mg\nPlan: daily weights", note
    )
    data = json.loads(json.dumps(scores.as_dict()))
    assert data["ungrounded_numbers"] == ["80 mg"]
    assert data["format"]["compliant"] is True


def test_reference_summaries_are_fully_grounded():
    for n in load_notes():
        scores = score_summary(n.reference.text, n)
        assert scores.number_grounding == 1.0, (n.id, scores.ungrounded_numbers)
        assert scores.medication_grounding == 1.0, (n.id, scores.ungrounded_medications)
        assert scores.format.compliant, (n.id, scores.format)
        assert scores.recall["medications"].score == 1.0, n.id


def test_number_grounding_accepts_unit_added_to_bare_source_number():
    assert number_grounding("Hemoglobin 8.9 g/dL", "Hemoglobin 7.1 g/dL, now 8.9.") == (1.0, [])

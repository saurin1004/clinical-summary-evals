import json

from clinical_summary_evals.dataset import load_notes
from clinical_summary_evals.judge import JudgeSpec
from clinical_summary_evals.judge_check import check_cases, load_planted, render_check, run_check
from clinical_summary_evals.providers import FakeProvider, Price


def test_planted_errors_file_matches_dataset():
    notes = {n.id: n for n in load_notes()}
    planted = load_planted()
    assert len(planted) == len(notes)
    for p in planted:
        note = notes[p["note_id"]]
        assert p["summary"] != note.reference.text
        assert p["error_type"] and p["description"]


def test_check_cases_pairs_clean_and_planted():
    cases = check_cases(load_notes(), load_planted())
    assert [c["kind"] for c in cases[:2]] == ["clean", "planted"]
    assert len(cases) == 20


def perfect_judge(notes, cases):
    """Flags exactly the planted summaries, to test the bookkeeping."""
    planted = {c["summary"] for c in cases if c["kind"] == "planted"}
    by_id = {n.id: n for n in notes}

    def respond(request):
        summary = request.prompt.split("<summary>\n")[1].split("\n</summary>")[0]
        label = "contradicted" if summary in planted else "supported"
        plan = by_id[request.note_id].key_facts.plan
        return json.dumps(
            {
                "claims": [{"claim": "c", "label": label, "evidence": ""}],
                "plan_items": [{"item": i, "covered": True} for i in range(1, len(plan) + 1)],
            }
        )

    return FakeProvider(respond, model="fake/judge")


def test_run_check_counts_catches_and_false_alarms():
    notes = load_notes()
    cases = check_cases(notes, load_planted())
    result = run_check(JudgeSpec(perfect_judge(notes, cases), Price(2, 6)), notes, cases)
    assert result["judge_caught"] == 10
    assert result["judge_false_alarms"] == 0
    assert result["judge_errors"] == 0
    # number grounding catches only the two duration changes ("6 weeks", "5 days")
    assert result["deterministic_caught"] == 2
    assert result["deterministic_false_alarms"] == 0
    assert result["judge_cost_usd"] > 0
    report = render_check(result)
    assert "| LLM judge | 10/10 | 0/10 |" in report
    assert "| Number + medication grounding | 2/10 | 0/10 |" in report


def test_judge_errors_are_counted_separately():
    notes = load_notes()
    cases = check_cases(notes, load_planted())[:4]
    result = run_check(JudgeSpec(FakeProvider(lambda r: "nope")), notes, cases)
    assert result["judge_errors"] == 4
    assert result["judge_caught"] == 0
    assert "error" in render_check(result)

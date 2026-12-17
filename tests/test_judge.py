import json

import pytest

from clinical_summary_evals.dataset import load_notes
from clinical_summary_evals.judge import (
    JudgeParseError,
    JudgeSpec,
    build_judge_request,
    judge_run,
    judge_summary,
    parse_verdict,
    pending_judgements,
    score_verdict,
)
from clinical_summary_evals.providers import Completion, FakeProvider, Price
from clinical_summary_evals.runner import ModelSpec, render_markdown, run_eval, run_to_dict


@pytest.fixture(scope="module")
def note():
    return next(n for n in load_notes() if n.id == "syn-002")  # 3 plan items


def verdict_json(note, labels=("supported", "supported"), covered=None):
    covered = covered if covered is not None else [True] * len(note.key_facts.plan)
    return json.dumps(
        {
            "claims": [
                {"claim": f"claim {i}", "label": label, "evidence": ""}
                for i, label in enumerate(labels)
            ],
            "plan_items": [{"item": i, "covered": c} for i, c in enumerate(covered, start=1)],
        }
    )


def test_request_lists_plan_items_and_asks_for_schema(note):
    request = build_judge_request(note, "Diagnoses: pneumonia")
    assert "1. complete antibiotic course" in request.prompt
    assert "3. repeat chest X-ray in 6 weeks" in request.prompt
    assert note.text in request.prompt
    assert "<summary>\nDiagnoses: pneumonia\n</summary>" in request.prompt
    assert request.response_format["type"] == "json_schema"
    assert request.response_format["json_schema"]["strict"] is True


def test_parse_accepts_code_fence(note):
    verdict = parse_verdict("```json\n" + verdict_json(note) + "\n```", note)
    assert len(verdict.claims) == 2


@pytest.mark.parametrize(
    "text, match",
    [
        ("not json", "not a valid verdict"),
        ('{"claims": [{"claim": "x", "label": "maybe"}], "plan_items": []}', "not a valid verdict"),
    ],
)
def test_parse_rejects_bad_output(note, text, match):
    with pytest.raises(JudgeParseError, match=match):
        parse_verdict(text, note)


def test_parse_rejects_wrong_plan_numbering(note):
    with pytest.raises(JudgeParseError, match="plan items"):
        parse_verdict(verdict_json(note, covered=[True]), note)


def test_parse_rejects_no_claims(note):
    with pytest.raises(JudgeParseError, match="no claims"):
        parse_verdict(verdict_json(note, labels=()), note)


def test_score_counts_labels_and_plan(note):
    verdict = parse_verdict(
        verdict_json(
            note,
            labels=("supported", "supported", "contradicted", "unsupported"),
            covered=[True, False, True],
        ),
        note,
    )
    scores = score_verdict(verdict, note)
    assert scores["claims"] == 4
    assert scores["faithfulness"] == 0.5
    assert scores["faithful"] is False
    assert scores["contradicted"] == 1
    assert scores["plan_coverage"] == pytest.approx(2 / 3)
    assert scores["plan_missed"] == ["primary care follow-up in 1 week"]
    assert [f["label"] for f in scores["flagged"]] == ["contradicted", "unsupported"]


def test_judge_summary_records_cost_and_scores(note):
    judge = FakeProvider(lambda r: verdict_json(note), model="fake/judge")
    out = judge_summary(JudgeSpec(judge, Price(2, 6)), note, "summary")
    assert out["error"] is None
    assert out["scores"]["faithful"] is True
    assert out["cost_usd"] > 0
    assert out["model"] == "fake/judge"


def test_judge_summary_keeps_raw_text_on_parse_error(note):
    out = judge_summary(JudgeSpec(FakeProvider(lambda r: "I think it is fine")), note, "summary")
    assert "not a valid verdict" in out["error"]
    assert out["raw"] == "I think it is fine"
    assert "scores" not in out


def test_judge_summary_truncated_is_error(note):
    class Truncating:
        model = "fake/t"

        def complete(self, request):
            return Completion("{", 10, request.max_tokens, truncated=True)

    out = judge_summary(JudgeSpec(Truncating()), note, "summary")
    assert out["error"].startswith("truncated")


def test_judge_summary_records_provider_failure(note):
    provider = FakeProvider(lambda r: "", fail_times=5)
    out = judge_summary(JudgeSpec(provider), note, "s", max_retries=1, sleep=lambda s: None)
    assert out["error"] == "simulated transient failure"
    assert out["attempts"] == 2


def make_run():
    notes = load_notes()[:3]
    refs = {n.id: n.reference.text for n in notes}
    models = [
        ModelSpec(FakeProvider(lambda r: refs[r.note_id], model="fake/a")),
        ModelSpec(FakeProvider(lambda r: "", model="fake/empty")),
    ]
    return notes, json.loads(json.dumps(run_to_dict(run_eval(models, notes, run_id="j"))))


def answer_for(notes):
    by_id = {n.id: n for n in notes}
    return lambda r: verdict_json(by_id[r.note_id], labels=("supported", "contradicted"))


def test_judge_run_skips_errors_and_already_judged():
    notes, data = make_run()
    judge = FakeProvider(answer_for(notes), model="fake/judge")
    spec = JudgeSpec(judge, Price(2, 6))
    assert len(pending_judgements(data, "fake/judge")) == 3
    assert judge_run(data, notes, spec) == 3  # the empty model's results are errors
    assert len(judge.calls) == 3
    assert judge_run(data, notes, spec) == 0
    assert judge_run(data, notes, spec, overwrite=True) == 3
    assert (
        judge_run(data, notes, JudgeSpec(FakeProvider(answer_for(notes), model="fake/other"))) == 3
    )


def test_judge_run_model_filter():
    notes, data = make_run()
    spec = JudgeSpec(FakeProvider(answer_for(notes), model="fake/judge"))
    assert judge_run(data, notes, spec, models=["fake/none"]) == 0


def test_judge_run_rejects_unknown_note_before_calling():
    notes, data = make_run()
    judge = FakeProvider(answer_for(notes), model="fake/judge")
    with pytest.raises(ValueError, match="not in the dataset"):
        judge_run(data, notes[:1], JudgeSpec(judge))
    assert judge.calls == []


def test_judged_run_summary_and_report():
    from clinical_summary_evals.runner import rescore

    notes, data = make_run()
    judge_run(
        data, notes, JudgeSpec(FakeProvider(answer_for(notes), model="fake/judge"), Price(2, 6))
    )
    fresh = rescore(data, notes)  # rescore keeps judge results
    summary = fresh["summary"]["fake/a"]
    assert summary["judged"] == 3
    assert summary["judge_faithful_rate"] == 0.0
    assert summary["judge_claim_support"] == 0.5
    assert summary["judge_contradicted"] == 3
    assert summary["judge_plan_coverage"] == 1.0
    assert summary["judge_cost_usd"] > 0
    assert fresh["summary"]["fake/empty"]["judged"] == 0
    report = render_markdown(fresh)
    assert "Judge: faithful" in report
    assert "Judge: fake/judge." in report


def test_report_without_judge_has_no_judge_columns():
    _, data = make_run()
    assert "Judge" not in render_markdown(data)

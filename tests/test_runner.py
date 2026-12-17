import json
from itertools import count

import pytest

from clinical_summary_evals.dataset import load_notes
from clinical_summary_evals.metrics import FormatSpec
from clinical_summary_evals.providers import (
    Completion,
    CompletionRequest,
    FakeProvider,
    Price,
    Provider,
)
from clinical_summary_evals.runner import (
    ModelSpec,
    build_request,
    render_markdown,
    run_eval,
    run_note,
    run_to_dict,
    summarize_model,
    write_results,
)


@pytest.fixture(scope="module")
def notes():
    return load_notes()[:3]


def echo_reference(notes):
    refs = {n.id: n.reference.text for n in notes}
    return lambda request: refs[request.note_id]


def fake_clock(step=0.25):
    ticks = count()
    return lambda: next(ticks) * step


def test_fake_provider_satisfies_protocol():
    assert isinstance(FakeProvider(lambda r: "x"), Provider)


def test_price_cost():
    assert Price(3.0, 15.0).cost(Completion("x", 1000, 200)) == pytest.approx(0.006)


def test_build_request_includes_note_limit_and_headings(notes):
    request = build_request(notes[0], FormatSpec(max_words=80, required_headings=("A", "B")))
    assert notes[0].text in request.prompt
    assert "at most 80 words" in request.prompt
    assert "A:\nB:" in request.prompt
    assert request.note_id == notes[0].id
    assert request.temperature == 0.0


def test_run_note_records_latency_tokens_cost_and_scores(notes):
    provider = FakeProvider(echo_reference(notes), model="fake/a")
    result = run_note(
        ModelSpec(provider, Price(1.0, 5.0)), notes[0], FormatSpec(), clock=fake_clock()
    )
    assert result.error is None
    assert result.latency_s == 0.25
    assert result.input_tokens > result.output_tokens > 0
    assert result.cost_usd == pytest.approx((result.input_tokens + 5 * result.output_tokens) / 1e6)
    assert result.scores["number_grounding"] == 1.0
    assert result.scores["format"]["compliant"] is True


def test_run_note_without_price_has_no_cost(notes):
    result = run_note(ModelSpec(FakeProvider(echo_reference(notes))), notes[0], FormatSpec())
    assert result.cost_usd is None


def test_run_note_retries_transient_errors(notes):
    provider = FakeProvider(echo_reference(notes), fail_times=2)
    sleeps = []
    result = run_note(
        ModelSpec(provider), notes[0], FormatSpec(), max_retries=2, sleep=sleeps.append
    )
    assert result.error is None
    assert result.attempts == 3
    assert sleeps == [1, 2]


def test_run_note_gives_up_after_max_retries(notes):
    provider = FakeProvider(echo_reference(notes), fail_times=5)
    result = run_note(
        ModelSpec(provider), notes[0], FormatSpec(), max_retries=1, sleep=lambda s: None
    )
    assert result.summary is None
    assert result.scores is None
    assert "simulated" in result.error
    assert len(provider.calls) == 2


def test_run_eval_covers_every_model_and_note(notes):
    models = [
        ModelSpec(FakeProvider(echo_reference(notes), model="fake/a")),
        ModelSpec(FakeProvider(lambda r: "Diagnoses: none", model="fake/b")),
    ]
    run = run_eval(models, notes, run_id="t1")
    assert [(r.model, r.note_id) for r in run.results] == [
        (m, n.id) for m in ("fake/a", "fake/b") for n in notes
    ]


def test_summary_separates_good_and_bad_models(notes):
    def bad(request):
        return "Diagnoses: none\nMedications: warfarin 999 mg"

    models = [
        ModelSpec(FakeProvider(echo_reference(notes), model="fake/good")),
        ModelSpec(FakeProvider(bad, model="fake/bad")),
    ]
    summary = run_to_dict(run_eval(models, notes, run_id="t2"))["summary"]
    good, worse = summary["fake/good"], summary["fake/bad"]
    assert good["number_grounding"] == 1.0
    assert worse["number_grounding"] == 0.0
    assert worse["medication_grounding"] < 1.0
    assert good["format_compliance"] == 1.0
    assert worse["format_compliance"] == 0.0
    assert good["diagnosis_recall"] > worse["diagnosis_recall"]


def test_summarize_model_counts_errors_and_skips_them():
    from clinical_summary_evals.runner import NoteResult

    failed = NoteResult("n1", "m", None, "boom", None, None, None, None, None)
    summary = summarize_model([failed])
    assert summary["errors"] == 1
    assert summary["number_grounding"] is None
    assert summary["latency_p50_s"] is None


def test_write_results_creates_json_and_markdown(tmp_path, notes):
    run = run_eval(
        [ModelSpec(FakeProvider(echo_reference(notes), model="fake/a"), Price(1, 5))],
        notes,
        run_id="t3",
    )
    out = write_results(run, tmp_path)
    data = json.loads((out / "results.json").read_text())
    assert data["run_id"] == "t3"
    assert len(data["results"]) == len(notes)
    report = (out / "report.md").read_text()
    assert "| fake/a |" in report
    assert report == render_markdown(data)


def test_request_is_plain_dataclass():
    request = CompletionRequest(system="s", prompt="p")
    assert request.max_tokens == 4096


def test_run_note_records_non_retryable_error_without_retry(notes):
    def broken(request):
        raise ValueError("bad request")

    provider = FakeProvider(broken)
    result = run_note(ModelSpec(provider), notes[0], FormatSpec(), sleep=lambda s: None)
    assert result.error == "ValueError: bad request"
    assert result.attempts == 1
    assert len(provider.calls) == 1


class TruncatingProvider:
    model = "fake/truncating"

    def complete(self, request):
        return Completion(
            "Diagnoses: heart", input_tokens=300, output_tokens=request.max_tokens, truncated=True
        )


class EmptyProvider:
    model = "fake/empty"

    def complete(self, request):
        return Completion("  ", input_tokens=300, output_tokens=50)


def test_truncated_answer_is_an_error_but_cost_is_counted(notes):
    result = run_note(
        ModelSpec(TruncatingProvider(), Price(1, 10)), notes[0], FormatSpec(), clock=fake_clock()
    )
    assert result.error == "truncated: hit max_tokens (4096)"
    assert result.scores is None
    assert result.cost_usd == pytest.approx((300 + 10 * 4096) / 1e6)
    assert result.latency_s == 0.25


def test_empty_answer_is_an_error_not_a_perfect_score(notes):
    result = run_note(ModelSpec(EmptyProvider()), notes[0], FormatSpec())
    assert result.error == "empty response"
    assert result.scores is None


def test_summary_counts_cost_and_latency_of_failed_calls(notes):
    run = run_eval(
        [ModelSpec(TruncatingProvider(), Price(1, 10))], notes, run_id="t4", clock=fake_clock()
    )
    summary = run_to_dict(run)["summary"]["fake/truncating"]
    assert summary["errors"] == len(notes)
    assert summary["number_grounding"] is None
    assert summary["total_cost_usd"] == pytest.approx(len(notes) * (300 + 10 * 4096) / 1e6)
    assert summary["latency_p50_s"] == 0.25


def test_rescore_recomputes_scores_and_keeps_errors(notes):
    from clinical_summary_evals.runner import rescore

    models = [
        ModelSpec(FakeProvider(echo_reference(notes), model="fake/a"), Price(1, 5)),
        ModelSpec(EmptyProvider()),
    ]
    data = json.loads(json.dumps(run_to_dict(run_eval(models, notes, run_id="t5"))))
    for r in data["results"]:
        if r["scores"]:
            r["scores"] = {"stale": True}
    fresh = rescore(data, notes)
    rescored = [r for r in fresh["results"] if r["model"] == "fake/a"]
    assert all(r["scores"]["number_grounding"] == 1.0 for r in rescored)
    failed = [r for r in fresh["results"] if r["model"] == "fake/empty"]
    assert all(r["error"] == "empty response" and r["scores"] is None for r in failed)
    assert (
        fresh["summary"]["fake/a"]["total_cost_usd"] == data["summary"]["fake/a"]["total_cost_usd"]
    )


def test_rescore_rejects_unknown_note(notes):
    from clinical_summary_evals.runner import rescore

    data = json.loads(
        json.dumps(
            run_to_dict(
                run_eval([ModelSpec(FakeProvider(echo_reference(notes)))], notes, run_id="t6")
            )
        )
    )
    with pytest.raises(ValueError, match="not in the dataset"):
        rescore(data, notes[:1])

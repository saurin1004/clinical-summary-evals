import json

import pytest

from clinical_summary_evals.calibration import (
    append_label,
    calibrate,
    cohen_kappa,
    item_id,
    label_items,
    labeling_session,
    load_labels,
    render_calibration,
)
from clinical_summary_evals.dataset import load_notes


@pytest.fixture(scope="module")
def notes():
    return load_notes()[:3]


def judged(faithful):
    return {
        "model": "fake/judge",
        "scores": {
            "faithful": faithful,
            "flagged": [] if faithful else [{"claim": "x", "label": "unsupported", "evidence": ""}],
        },
    }


@pytest.fixture
def data(notes):
    results = []
    for model in ("m/a", "m/b"):
        for n in notes:
            results.append(
                {"note_id": n.id, "model": model, "summary": n.reference.text, "error": None}
            )
    results.append(
        {"note_id": notes[0].id, "model": "m/broken", "summary": None, "error": "empty response"}
    )
    return {"run_id": "r1", "results": results}


def test_label_items_skip_errors(data):
    assert len(label_items(data)) == 6


@pytest.mark.parametrize(
    "pairs, expected",
    [
        ([(True, True), (False, False)] * 5, 1.0),
        ([(True, False), (False, True)] * 5, -1.0),
        ([(True, True), (False, False), (True, False), (False, True)], 0.0),
    ],
)
def test_cohen_kappa(pairs, expected):
    assert cohen_kappa(pairs) == pytest.approx(expected)


def test_cohen_kappa_textbook_example():
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no -> po 0.7, pe 0.5, kappa 0.4
    pairs = [(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15
    assert cohen_kappa(pairs) == pytest.approx(0.4)


def test_cohen_kappa_undefined_cases():
    assert cohen_kappa([]) is None
    assert cohen_kappa([(False, False)] * 4) is None


def test_labels_later_line_wins(tmp_path):
    path = tmp_path / "labels.jsonl"
    append_label(path, {"id": "a", "faithful": True})
    append_label(path, {"id": "a", "faithful": False})
    assert load_labels(path)["a"]["faithful"] is False
    assert load_labels(tmp_path / "missing.jsonl") == {}


def test_labels_reject_non_boolean(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps({"id": "a", "faithful": None}) + "\n")
    with pytest.raises(ValueError, match="true or false"):
        load_labels(path)


def scripted(answers):
    answers = iter(answers)
    prompts = []

    def input_fn(prompt):
        prompts.append(prompt)
        return next(answers)

    return input_fn, prompts


def test_labeling_session_is_blind_resumable_and_records(tmp_path, data, notes):
    path = tmp_path / "labels.jsonl"
    shown = []
    input_fn, _ = scripted(["y", "n", "dose is wrong", "maybe", "s", "q"])
    count = labeling_session(
        data, notes, path, labeler="tester", input_fn=input_fn, print_fn=shown.append
    )
    assert count == 2
    labels = load_labels(path)
    assert sorted(label["faithful"] for label in labels.values()) == [False, True]
    wrong = next(label for label in labels.values() if not label["faithful"])
    assert wrong["comment"] == "dose is wrong"
    assert wrong["labeler"] == "tester"
    text = "\n".join(shown)
    assert "m/a" not in text and "m/b" not in text  # model names hidden

    # resume: only the 4 unlabeled items are offered
    input_fn, prompts = scripted(["y"] * 4)
    assert labeling_session(data, notes, path, input_fn=input_fn, print_fn=lambda s: None) == 4
    assert len(load_labels(path)) == 6
    assert input_fn and len(prompts) == 4


def test_labeling_order_is_shuffled_but_reproducible(tmp_path, data, notes):
    def order(seed):
        seen = []
        input_fn, _ = scripted(["s"] * 6)
        labeling_session(
            data,
            notes,
            tmp_path / f"l{seed}.jsonl",
            seed=seed,
            input_fn=input_fn,
            print_fn=lambda s: seen.append(s) if s.startswith("\n===") else None,
        )
        return seen

    assert order(1) == order(1)


def test_calibrate_confusion_and_disagreements(data):
    items = label_items(data)
    # judge verdicts: unfaithful, unfaithful, faithful, faithful, faithful, faithful
    for r, verdict in zip(items, [False, False, True, True, True, True], strict=True):
        r["judge"] = judged(verdict)
    # human labels: unfaithful, faithful, unfaithful, faithful, faithful, (unlabeled)
    labels = {}
    for r, faithful in zip(items[:5], [False, True, False, True, True], strict=True):
        labels[item_id(r)] = {"id": item_id(r), "faithful": faithful, "comment": "c"}
    result = calibrate(data, labels)
    assert result["compared"] == 5
    assert result["labeled"] == 5
    assert result["confusion"] == {
        "both_unfaithful": 1,
        "judge_only": 1,
        "human_only": 1,
        "both_faithful": 2,
    }
    assert result["agreement"] == pytest.approx(0.6)
    assert result["judge_precision"] == 0.5
    assert result["judge_recall"] == 0.5
    assert result["kappa"] == pytest.approx(
        cohen_kappa([(True, True), (False, True), (True, False), (False, False), (False, False)])
    )
    assert len(result["disagreements"]) == 2
    report = render_calibration(result)
    assert "| Judge: unfaithful | 1 | 1 |" in report
    assert "## Disagreements" in report


def test_calibrate_ignores_unjudged_items(data):
    labels = {item_id(r): {"id": item_id(r), "faithful": True} for r in label_items(data)}
    result = calibrate(data, labels)
    assert result["compared"] == 0
    assert result["agreement"] is None
    assert "n/a" in render_calibration(result)

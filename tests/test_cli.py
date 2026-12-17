from clinical_summary_evals.cli import main


def test_main_without_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out


def test_dry_run_prints_estimate_without_calls(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--dry-run", "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "2 notes x" in out
    assert "total: $" in out


def test_real_run_refuses_without_key(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert main(["run", "--limit", "1", "--results-dir", str(tmp_path)]) == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().out
    assert not any(tmp_path.iterdir())


def test_real_run_refuses_over_cost_limit(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    assert main(["run", "--max-cost", "0.000001", "--results-dir", str(tmp_path)]) == 2
    assert "exceeds --max-cost" in capsys.readouterr().out


def test_unknown_model_filter_is_an_error(monkeypatch, tmp_path):
    import pytest

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        main(["run", "--dry-run", "--model", "nope/nope"])


def test_fake_run_scores_corrupted_model_lower(tmp_path):
    import json

    assert main(["run", "--fake", "--results-dir", str(tmp_path), "--run-id", "demo"]) == 0
    summary = json.loads((tmp_path / "demo" / "results.json").read_text())["summary"]
    ref, bad = summary["fake/reference"], summary["fake/corrupted"]
    assert ref["number_grounding"] == 1.0
    assert bad["number_grounding"] < 1.0
    assert ref["format_compliance"] == 1.0
    assert bad["format_compliance"] == 0.0
    assert bad["plan_recall"] < ref["plan_recall"]


def test_rescore_rewrites_saved_run(tmp_path, capsys):
    import json

    assert main(["run", "--fake", "--results-dir", str(tmp_path), "--run-id", "r"]) == 0
    path = tmp_path / "r" / "results.json"
    data = json.loads(path.read_text())
    data["summary"] = {}
    path.write_text(json.dumps(data))
    assert main(["rescore", str(tmp_path / "r")]) == 0
    assert set(json.loads(path.read_text())["summary"]) == {"fake/reference", "fake/corrupted"}
    assert (tmp_path / "r" / "report.md").exists()


def test_judge_dry_run_on_saved_fake_run(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["run", "--fake", "--results-dir", str(tmp_path), "--run-id", "r"]) == 0
    capsys.readouterr()
    assert main(["judge", str(tmp_path / "r"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "20 summaries to judge" in out
    assert "Upper-bound cost" in out


def test_judge_refuses_without_key(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert main(["run", "--fake", "--results-dir", str(tmp_path), "--run-id", "r"]) == 0
    assert main(["judge", str(tmp_path / "r"), "--max-cost", "100"]) == 2
    assert "OPENROUTER_API_KEY" in capsys.readouterr().out


def test_judge_check_dry_run(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert main(["judge-check", "--dry-run"]) == 0
    assert "20 cases to judge" in capsys.readouterr().out


def test_label_and_calibrate_commands(tmp_path, monkeypatch, capsys):
    import json

    from clinical_summary_evals.calibration import item_id, label_items

    monkeypatch.chdir(tmp_path)
    assert main(["run", "--fake", "--results-dir", str(tmp_path), "--run-id", "r"]) == 0
    run_dir = tmp_path / "r"
    labels = tmp_path / "labels.jsonl"

    # no judge verdicts yet
    assert main(["calibrate", str(run_dir), "--labels", str(labels)]) == 1

    data = json.loads((run_dir / "results.json").read_text())
    for r in label_items(data):
        faithful = r["model"] == "fake/reference"
        r["judge"] = {"model": "j", "scores": {"faithful": faithful, "flagged": []}}
        labels.open("a").write(json.dumps({"id": item_id(r), "faithful": faithful}) + "\n")
    (run_dir / "results.json").write_text(json.dumps(data))

    capsys.readouterr()
    assert main(["calibrate", str(run_dir), "--labels", str(labels)]) == 0
    out = capsys.readouterr().out
    assert "| Agreement | 1.000 |" in out
    assert "| Cohen's kappa | 1.000 |" in out
    assert (run_dir / "calibration.md").exists()

    answers = iter(["q"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert main(["label", str(run_dir), "--labels", str(tmp_path / "new.jsonl")]) == 0

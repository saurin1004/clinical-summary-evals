from clinical_summary_evals.cli import main


def test_main_without_command_prints_help(capsys):
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out


def test_run_requires_fake_until_providers_exist(capsys):
    import pytest

    with pytest.raises(SystemExit):
        main(["run"])
    assert "--fake" in capsys.readouterr().err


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

import pytest

from clinical_summary_evals.config import estimate_max_cost, load_model_configs
from clinical_summary_evals.dataset import load_notes


def test_bundled_models_file_loads():
    configs = load_model_configs()
    assert len(configs) >= 3
    assert all(c.price.input_per_mtok > 0 and c.price.output_per_mtok > 0 for c in configs)


def test_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "m.toml"
    entry = '[[models]]\nid = "a/b"\ninput_per_mtok = 1\noutput_per_mtok = 2\n'
    path.write_text(entry * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_model_configs(path)


def test_rejects_empty_file(tmp_path):
    path = tmp_path / "m.toml"
    path.write_text("")
    with pytest.raises(ValueError, match="no"):
        load_model_configs(path)


def test_optional_base_url_and_key_env(tmp_path):
    path = tmp_path / "m.toml"
    path.write_text(
        '[[models]]\nid = "local/x"\ninput_per_mtok = 0.5\noutput_per_mtok = 1\n'
        'base_url = "http://localhost:8000/v1"\napi_key_env = "LOCAL_KEY"\n'
    )
    [config] = load_model_configs(path)
    assert config.base_url == "http://localhost:8000/v1"
    assert config.api_key_env == "LOCAL_KEY"


def test_estimate_scales_with_price_and_notes(tmp_path):
    path = tmp_path / "m.toml"
    path.write_text(
        '[[models]]\nid = "cheap"\ninput_per_mtok = 1\noutput_per_mtok = 1\n'
        '[[models]]\nid = "dear"\ninput_per_mtok = 10\noutput_per_mtok = 10\n'
    )
    configs = load_model_configs(path)
    notes = load_notes()
    one = estimate_max_cost(configs, notes[:1])
    two = estimate_max_cost(configs, notes[:2])
    assert one["dear"] == pytest.approx(10 * one["cheap"])
    assert two["cheap"] > one["cheap"]
    # output is bounded by max_tokens (4096) per note
    assert one["cheap"] > 4096 / 1e6


def test_bundled_judge_config_loads_and_is_not_a_compared_model():
    from clinical_summary_evals.config import load_judge_config

    judge = load_judge_config()
    compared = {c.id for c in load_model_configs()}
    assert judge.id not in compared
    assert judge.id.split("/")[0] not in {c.split("/")[0] for c in compared}


def test_missing_judge_section_is_an_error(tmp_path):
    from clinical_summary_evals.config import load_judge_config

    path = tmp_path / "m.toml"
    path.write_text('[[models]]\nid = "a/b"\ninput_per_mtok = 1\noutput_per_mtok = 2\n')
    with pytest.raises(ValueError, match="judge"):
        load_judge_config(path)


def test_input_estimate_adds_structured_output_overhead():
    from clinical_summary_evals.config import STRUCTURED_OUTPUT_OVERHEAD, estimate_input_tokens
    from clinical_summary_evals.providers import CompletionRequest

    plain = CompletionRequest(system="s" * 35, prompt="p" * 315)
    structured = CompletionRequest(
        system="s" * 35, prompt="p" * 315, response_format={"type": "json_object"}
    )
    assert estimate_input_tokens(plain) == pytest.approx(1.3 * 100)
    assert (
        estimate_input_tokens(structured)
        > estimate_input_tokens(plain) + STRUCTURED_OUTPUT_OVERHEAD
    )


def test_output_bound_allows_reasoning_overrun():
    from clinical_summary_evals.config import request_cost_bound
    from clinical_summary_evals.providers import CompletionRequest, Price

    request = CompletionRequest(system="", prompt="", max_tokens=1000)
    assert request_cost_bound(request, Price(0, 1)) == pytest.approx(1.5 * 1000 / 1e6)

"""Model lineup from models.toml, and an upper-bound cost estimate before any call is made."""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from clinical_summary_evals.dataset import Note
from clinical_summary_evals.metrics import DEFAULT_FORMAT, FormatSpec
from clinical_summary_evals.providers import Price, approx_tokens
from clinical_summary_evals.runner import build_request

DEFAULT_MODELS_FILE = Path(__file__).resolve().parents[2] / "models.toml"


@dataclass(frozen=True)
class ModelConfig:
    id: str
    price: Price
    base_url: str | None = None
    api_key_env: str | None = None


def load_model_configs(path: Path | str = DEFAULT_MODELS_FILE) -> list[ModelConfig]:
    with Path(path).open("rb") as f:
        data = tomllib.load(f)
    configs = []
    for entry in data.get("models", []):
        configs.append(
            ModelConfig(
                id=entry["id"],
                price=Price(float(entry["input_per_mtok"]), float(entry["output_per_mtok"])),
                base_url=entry.get("base_url"),
                api_key_env=entry.get("api_key_env"),
            )
        )
    ids = [c.id for c in configs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate model ids in {path}")
    if not configs:
        raise ValueError(f"no [[models]] entries in {path}")
    return configs


def load_judge_config(path: Path | str = DEFAULT_MODELS_FILE) -> ModelConfig:
    with Path(path).open("rb") as f:
        entry = tomllib.load(f).get("judge")
    if not entry:
        raise ValueError(f"no [judge] section in {path}")
    return ModelConfig(
        id=entry["id"],
        price=Price(float(entry["input_per_mtok"]), float(entry["output_per_mtok"])),
        base_url=entry.get("base_url"),
        api_key_env=entry.get("api_key_env"),
    )


def estimate_judge_cost(config: ModelConfig, pairs: Sequence[tuple[Note, str]]) -> float:
    """Upper bound for judging (note, summary) pairs: prompt +30%, full max_tokens out."""
    from clinical_summary_evals.judge import build_judge_request

    total = 0.0
    for note, summary in pairs:
        request = build_judge_request(note, summary)
        input_tokens = 1.3 * (approx_tokens(request.system) + approx_tokens(request.prompt))
        total += (
            input_tokens * config.price.input_per_mtok
            + request.max_tokens * config.price.output_per_mtok
        ) / 1_000_000
    return total


def estimate_max_cost(
    configs: Sequence[ModelConfig], notes: Sequence[Note], spec: FormatSpec = DEFAULT_FORMAT
) -> dict[str, float]:
    """Upper bound per model: prompt tokens (approximate, +30%) plus max_tokens of output."""
    per_model = {}
    for config in configs:
        total = 0.0
        for note in notes:
            request = build_request(note, spec)
            input_tokens = 1.3 * (approx_tokens(request.system) + approx_tokens(request.prompt))
            total += (
                input_tokens * config.price.input_per_mtok
                + request.max_tokens * config.price.output_per_mtok
            ) / 1_000_000
        per_model[config.id] = total
    return per_model

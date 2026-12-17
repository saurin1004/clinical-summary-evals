"""Model lineup from models.toml, and a cost estimate made before any call."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from clinical_summary_evals.dataset import Note
from clinical_summary_evals.metrics import DEFAULT_FORMAT, FormatSpec
from clinical_summary_evals.providers import CompletionRequest, Price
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


# Reasoning tokens are billed as output, and some providers do not count them against
# max_tokens: the judge used up to 5,622 output tokens with max_tokens=4096 (1.37x).
OUTPUT_OVERRUN = 1.5
# Margin on the input estimate, which is made without the provider's tokenizer.
INPUT_MARGIN = 1.3


# With a JSON schema response format the provider adds its own instructions: the judge's
# billed input was about 1,000 tokens more than its prompt and schema (2026-12-17 run).
STRUCTURED_OUTPUT_OVERHEAD = 1000


def estimate_input_tokens(request: CompletionRequest) -> float:
    """About 3.5 characters per token for prose; JSON schemas are denser, about 3."""
    text = request.system + request.prompt
    tokens = len(text) / 3.5
    if request.response_format:
        tokens += len(json.dumps(request.response_format)) / 3.0 + STRUCTURED_OUTPUT_OVERHEAD
    return INPUT_MARGIN * tokens


def request_cost_bound(request: CompletionRequest, price: Price) -> float:
    """Cost estimate that should not be exceeded: input with margin, output at the cap
    times OUTPUT_OVERRUN. It is an estimate, not a guarantee from the provider."""
    output_tokens = OUTPUT_OVERRUN * request.max_tokens
    return (
        estimate_input_tokens(request) * price.input_per_mtok
        + output_tokens * price.output_per_mtok
    ) / 1_000_000


def estimate_judge_cost(config: ModelConfig, pairs: Sequence[tuple[Note, str]]) -> float:
    from clinical_summary_evals.judge import build_judge_request

    return sum(request_cost_bound(build_judge_request(n, s), config.price) for n, s in pairs)


def estimate_max_cost(
    configs: Sequence[ModelConfig], notes: Sequence[Note], spec: FormatSpec = DEFAULT_FORMAT
) -> dict[str, float]:
    return {
        c.id: sum(request_cost_bound(build_request(n, spec), c.price) for n in notes)
        for c in configs
    }

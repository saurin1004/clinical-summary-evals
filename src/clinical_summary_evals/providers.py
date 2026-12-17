"""One interface for every model: a request in, text plus token counts out.

Real API adapters implement `Provider`. `FakeProvider` is for tests and dry runs and never
makes a network call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class CompletionRequest:
    system: str
    prompt: str
    # Reasoning models spend output tokens thinking before they answer; 1024 was too few
    # for several of them on the first real run (the answer was cut off or empty).
    max_tokens: int = 4096
    temperature: float = 0.0
    note_id: str | None = None  # for logging and fakes; adapters do not send it


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    truncated: bool = False  # stopped at max_tokens


@runtime_checkable
class Provider(Protocol):
    @property
    def model(self) -> str:
        """Identifier used in results, e.g. "<vendor>/<model-id>"."""
        ...

    def complete(self, request: CompletionRequest) -> Completion: ...


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input_per_mtok: float
    output_per_mtok: float

    def cost(self, completion: Completion) -> float:
        return (
            completion.input_tokens * self.input_per_mtok
            + completion.output_tokens * self.output_per_mtok
        ) / 1_000_000


class ProviderError(RuntimeError):
    """Raised by adapters for failures worth retrying (rate limits, timeouts, 5xx)."""


def approx_tokens(text: str) -> int:
    """Rough count for fakes only: about 0.75 words per token for English prose."""
    return max(1, round(len(text.split()) / 0.75))


@dataclass
class FakeProvider:
    """Answers with `respond(request)`; counts tokens approximately.

    `fail_times` makes the first N calls raise ProviderError, to exercise retries.
    """

    respond: Callable[[CompletionRequest], str]
    model: str = "fake/echo"
    fail_times: int = 0
    calls: list[CompletionRequest] = field(default_factory=list)

    def complete(self, request: CompletionRequest) -> Completion:
        self.calls.append(request)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ProviderError("simulated transient failure")
        text = self.respond(request)
        return Completion(
            text=text,
            input_tokens=approx_tokens(request.system) + approx_tokens(request.prompt),
            output_tokens=approx_tokens(text),
        )

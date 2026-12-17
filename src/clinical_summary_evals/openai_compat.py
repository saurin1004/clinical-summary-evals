"""Adapter for any OpenAI-compatible chat completions API (OpenRouter, OpenAI, vLLM, ...).

OpenRouter is the default: one key reaches models from every vendor, so the comparison
does not need a separate SDK per vendor. Its routing adds some latency on top of the
model's own, which is the same for every model in a run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import httpx

from clinical_summary_evals.providers import Completion, CompletionRequest, ProviderError

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class ProviderRequestError(RuntimeError):
    """A failure that retrying will not fix (bad key, unknown model, malformed request)."""


@dataclass
class OpenAICompatibleProvider:
    model: str
    base_url: str = OPENROUTER_BASE_URL
    api_key_env: str = "OPENROUTER_API_KEY"
    timeout_s: float = 120.0
    client: httpx.Client | None = None
    reported_costs: list[float] = field(default_factory=list)

    def _client(self) -> httpx.Client:
        if self.client is None:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise ProviderRequestError(f"{self.api_key_env} is not set")
            self.client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout_s,
                headers={"Authorization": f"Bearer {key}"},
            )
        return self.client

    def complete(self, request: CompletionRequest) -> Completion:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.response_format is not None:
            body["response_format"] = request.response_format
        try:
            response = self._client().post("/chat/completions", json=body)
        except httpx.TransportError as e:
            raise ProviderError(f"{type(e).__name__}: {e}") from e

        if response.status_code in RETRYABLE_STATUS:
            raise ProviderError(f"HTTP {response.status_code}: {response.text[:200]}")
        if response.status_code >= 400:
            raise ProviderRequestError(f"HTTP {response.status_code}: {response.text[:200]}")

        data = response.json()
        if "error" in data:  # OpenRouter can return 200 with an upstream error body
            raise ProviderError(f"upstream error: {str(data['error'])[:200]}")
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
            usage = data["usage"]
            completion = Completion(
                text=text.strip(),
                input_tokens=int(usage["prompt_tokens"]),
                output_tokens=int(usage["completion_tokens"]),
                truncated=choice.get("finish_reason") == "length",
            )
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ProviderError(f"unexpected response shape: {str(data)[:200]}") from e
        if isinstance(usage.get("cost"), int | float):
            self.reported_costs.append(float(usage["cost"]))
        return completion

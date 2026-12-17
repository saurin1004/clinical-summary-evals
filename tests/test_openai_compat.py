import json

import httpx
import pytest

from clinical_summary_evals.openai_compat import OpenAICompatibleProvider, ProviderRequestError
from clinical_summary_evals.providers import CompletionRequest, Provider, ProviderError

REQUEST = CompletionRequest(system="sys", prompt="summarize this", note_id="n1")


def provider_with(handler):
    client = httpx.Client(
        base_url="https://example.test/v1", transport=httpx.MockTransport(handler)
    )
    return OpenAICompatibleProvider(model="vendor/model-x", client=client)


def ok_body(content="Diagnoses: HF", cost=None):
    usage = {"prompt_tokens": 120, "completion_tokens": 30}
    if cost is not None:
        usage["cost"] = cost
    return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": usage}


def test_is_a_provider():
    assert isinstance(OpenAICompatibleProvider(model="m"), Provider)


def test_sends_chat_request_and_parses_usage():
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body("  Diagnoses: HF\n", cost=0.0004))

    provider = provider_with(handler)
    completion = provider.complete(REQUEST)
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["model"] == "vendor/model-x"
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "summarize this"},
    ]
    assert seen["body"]["temperature"] == 0.0
    assert "note_id" not in json.dumps(seen["body"])
    assert completion.text == "Diagnoses: HF"
    assert (completion.input_tokens, completion.output_tokens) == (120, 30)
    assert provider.reported_costs == [0.0004]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retryable_status_raises_provider_error(status):
    provider = provider_with(lambda r: httpx.Response(status, text="busy"))
    with pytest.raises(ProviderError, match=str(status)):
        provider.complete(REQUEST)


@pytest.mark.parametrize("status", [400, 401, 404])
def test_client_errors_are_not_retryable(status):
    provider = provider_with(lambda r: httpx.Response(status, text="bad"))
    with pytest.raises(ProviderRequestError, match=str(status)):
        provider.complete(REQUEST)


def test_error_body_with_200_is_retryable():
    provider = provider_with(
        lambda r: httpx.Response(200, json={"error": {"message": "upstream down"}})
    )
    with pytest.raises(ProviderError, match="upstream"):
        provider.complete(REQUEST)


def test_transport_error_is_retryable():
    def handler(request):
        raise httpx.ConnectTimeout("timed out")

    with pytest.raises(ProviderError, match="ConnectTimeout"):
        provider_with(handler).complete(REQUEST)


def test_malformed_body_is_retryable():
    provider = provider_with(lambda r: httpx.Response(200, json={"choices": []}))
    with pytest.raises(ProviderError, match="unexpected response"):
        provider.complete(REQUEST)


def test_null_content_becomes_empty_text():
    provider = provider_with(lambda r: httpx.Response(200, json=ok_body(content=None)))
    assert provider.complete(REQUEST).text == ""


def test_missing_key_fails_without_request(monkeypatch):
    monkeypatch.delenv("SOME_KEY", raising=False)
    provider = OpenAICompatibleProvider(model="m", api_key_env="SOME_KEY")
    with pytest.raises(ProviderRequestError, match="SOME_KEY is not set"):
        provider.complete(REQUEST)


def test_finish_reason_length_marks_truncated():
    body = ok_body(content="")
    body["choices"][0]["finish_reason"] = "length"
    completion = provider_with(lambda r: httpx.Response(200, json=body)).complete(REQUEST)
    assert completion.truncated is True


def test_finish_reason_stop_is_not_truncated():
    body = ok_body()
    body["choices"][0]["finish_reason"] = "stop"
    assert (
        provider_with(lambda r: httpx.Response(200, json=body)).complete(REQUEST).truncated is False
    )

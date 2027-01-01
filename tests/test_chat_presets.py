"""Exercise the public provider factories with a real HTTP client and fake wire."""

import json
import sqlite3
from contextlib import aclosing, closing
from functools import partial

import httpx
import pytest

import llm_gateway as gateway


def paid(**overrides):
    settings = dict(
        api_key="ci-key",
        model="gpt-4.1-mini",
        max_context_tokens=8192,
        cost_per_1k_input=0.01,
        cost_per_1k_output=0.02,
    )
    return gateway.cheaper_inference_provider(**{**settings, **overrides})


def mock_http(monkeypatch, respond):
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)),
    )


async def test_presets_use_separate_credentials_and_only_send_on_submit(monkeypatch):
    seen = []

    def respond(request):
        seen.append(request)
        return httpx.Response(
            200,
            headers={"x-ratelimit-remaining-requests": "3"},
            json={
                "choices": [
                    {"message": {"content": "answer"}, "finish_reason": "length"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.example/v1")
    mock_http(monkeypatch, respond)
    ci = paid()
    free = gateway.freeai_provider("free-key")
    assert (ci.name, free.name) == ("cheaper-inference", "freeai")
    assert not seen
    assert ci.estimated_cost(1000, 1000) == pytest.approx(0.03)
    assert free.estimated_cost(1000, 1000) == 0
    for provider, endpoint, model, key in (
        (ci, "https://api.cheaperinference.com/v1", "gpt-4.1-mini", "ci-key"),
        (free, "https://www.freeai.com/api/v1", "auto/chat:free", "free-key"),
    ):
        async with provider.client, gateway.LLMGateway([provider]) as app:
            reply = await app.submit(gateway.LLMRequest("hello", max_tokens=5))
            with pytest.raises(gateway.NoEligibleProviderError):
                await app.submit(gateway.LLMRequest("skip", needs_strict_json=True))
            with pytest.raises(gateway.ProviderError, match="model"):
                await provider.complete(gateway.LLMRequest("skip", model="other"))
        assert len(seen) == 1
        request = seen.pop()
        assert str(request.url) == endpoint + "/chat/completions"
        assert request.headers["authorization"] == f"Bearer {key}"
        assert request.headers.get("x-ci-model-lock") == ("1" if provider is ci else None)
        assert json.loads(request.content) == {
            "model": model,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 5,
        }
        assert reply.provider == provider.name
        assert reply.text == "answer" and reply.was_truncated
        assert (reply.input_tokens, reply.output_tokens) == (10, 5)
        assert provider.limiter.requests.available < 4
        assert not provider.capabilities.supports_logprobs
        assert not provider.supports_batching


async def test_named_models_store_their_own_rates(monkeypatch, tmp_path):
    models = []

    def respond(request):
        assert request.headers["x-ci-model-lock"] == "1"
        models.append(json.loads(request.content)["model"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "answer"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    mock_http(monkeypatch, respond)
    small = paid(name=" small ", max_context_tokens=32)
    large = paid(
        name="large", model="gpt-4.1", cost_per_1k_input=0.1, cost_per_1k_output=0.2
    )
    path = tmp_path / "run.db"
    async with (
        small.client,
        large.client,
        aclosing(gateway.RunStore(path)) as store,
        gateway.LLMGateway([small, large], store=store) as app,
    ):
        short = await app.submit(gateway.LLMRequest("short", max_tokens=5))
        # Only the larger model can fit this completion.
        long = await app.submit(gateway.LLMRequest("long", max_tokens=128))

    assert models == ["gpt-4.1-mini", "gpt-4.1"]
    assert short.provider == small.name == "small"
    assert long.provider == large.name == "large"
    with closing(sqlite3.connect(path)) as db:
        costs = dict(db.execute("SELECT provider, cost FROM requests"))
    assert costs == pytest.approx({"small": 0.0002, "large": 0.002})


async def test_model_lock_stays_off_for_renamed_freeai(monkeypatch):
    def respond(request):
        assert request.url.host == "www.freeai.com"
        assert "x-ci-model-lock" not in request.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    mock_http(monkeypatch, respond)
    provider = gateway.freeai_provider("key", name="cheaper-inference")
    async with provider.client:
        reply = await provider.complete(gateway.LLMRequest("hello"))
    assert reply.provider == provider.name == "cheaper-inference"


def test_presets_fail_before_creating_a_client_for_invalid_inputs():
    with pytest.raises(ValueError, match="name"):
        paid(name=" ")
    with pytest.raises(ValueError, match="name"):
        gateway.freeai_provider("key", name="")
    with pytest.raises(ValueError, match="key"):
        gateway.freeai_provider("   ")
    with pytest.raises(ValueError, match="key"):
        paid(api_key="")
    with pytest.raises(ValueError, match="model"):
        gateway.freeai_provider("key", model="unpriced-model")
    with pytest.raises(ValueError, match="model"):
        paid(model=" ")
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cost"):
            paid(cost_per_1k_input=bad)


async def test_rate_limit_preserves_retry_after_without_echoing_error_body(monkeypatch):
    def respond(request):
        return httpx.Response(
            429, headers={"Retry-After": "7"}, json={"error": {"message": "private"}}
        )

    mock_http(monkeypatch, respond)
    provider = gateway.freeai_provider("key", model="auto/coding:free")
    async with provider.client:
        with pytest.raises(gateway.RateLimitError) as error:
            await provider.complete(gateway.LLMRequest("hello"))
    assert error.value.retry_after == 7
    assert "private" not in str(error.value)


@pytest.mark.parametrize("usage", [None, {"completion_tokens": 0}])
async def test_missing_usage_keeps_the_estimate_but_respects_a_reported_zero(
    monkeypatch, usage
):
    def respond(request):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "answer"}}], "usage": usage},
        )

    mock_http(monkeypatch, respond)
    provider = paid()
    request = gateway.LLMRequest("question", max_tokens=15)
    async with provider.client:
        reply = await provider.complete(request)
    assert reply.input_tokens == request.estimated_input_tokens()
    assert reply.output_tokens == (15 if usage is None else 0)

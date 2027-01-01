"""Text chat presets with separate keys and per-model routing costs."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, Any

from ..types import LLMRequest, LLMResponse, ProviderCapabilities, ProviderError
from .base import Provider
from .http import OpenAICompatibleClient

if TYPE_CHECKING:
    import httpx

_CHEAPER_INFERENCE_URL = "https://api.cheaperinference.com/v1"


class _ChatClient(OpenAICompatibleClient):
    def extra_body_params(self, request: LLMRequest) -> dict[str, Any]:
        # The router and the budget ledger use this provider's configured rates.
        # A per-request override could send a different model at the wrong price.
        if request.model and request.model != self.model:
            raise ProviderError(
                "Choose the model when building this provider",
                status=400,
                provider=self.provider_name,
            )
        return {}

    def _error_message(self, response: httpx.Response) -> str:
        # Upstream error bodies can echo credentials or prompt text.
        return f"{self.provider_name} rejected the request"

    def _parse_response(self, request: LLMRequest, body: dict[str, Any]) -> LLMResponse:
        result = super()._parse_response(request, body)
        # A missing count isn't a zero-cost call. Retain the gateway's reservation
        # estimate for just that count, including for token-only budgets.
        usage = body.get("usage") or {}
        if usage.get("prompt_tokens") is None:
            result.input_tokens = request.estimated_input_tokens()
        if usage.get("completion_tokens") is None:
            result.output_tokens = request.max_tokens
        return result


def _provider(
    name: str,
    url: str,
    api_key: str,
    model: str,
    capabilities: ProviderCapabilities,
    *,
    timeout: float = 60.0,
    **kwargs: Any,
) -> Provider:
    name = name.strip()
    if not name:
        raise ValueError("provider name must not be blank")
    if not api_key.strip():
        raise ValueError(f"{name} requires an API key")
    if not model.strip() or capabilities.max_context_tokens < 1:
        raise ValueError("set a model and a positive context window")
    headers = {"x-ci-model-lock": "1"} if url == _CHEAPER_INFERENCE_URL else None
    client = _ChatClient(
        base_url=url,
        api_key=api_key.strip(),
        model=model.strip(),
        provider_name=name,
        timeout=timeout,
        default_headers=headers,
    )
    provider = Provider(name, client, capabilities, **kwargs)
    client.on_headers = provider.limiter.sync_from_headers
    return provider


def cheaper_inference_provider(
    api_key: str,
    *,
    model: str,
    max_context_tokens: int,
    cost_per_1k_input: float,
    cost_per_1k_output: float,
    name: str = "cheaper-inference",
    **kwargs: Any,
) -> Provider:
    """Pin a Cheaper Inference chat model and supply its current per-1K prices."""
    for cost in (cost_per_1k_input, cost_per_1k_output):
        if not isfinite(cost) or cost <= 0:
            raise ValueError("set positive, finite input and output costs per 1K tokens")
    return _provider(
        name,
        _CHEAPER_INFERENCE_URL,
        api_key,
        model,
        ProviderCapabilities(
            max_context_tokens=max_context_tokens,
            cost_per_1k_input=cost_per_1k_input,
            cost_per_1k_output=cost_per_1k_output,
        ),
        **kwargs,
    )


def freeai_provider(
    api_key: str, *, model: str = "auto/chat:free", name: str = "freeai", **kwargs: Any
) -> Provider:
    """Build a FreeAI provider for one of the free Auto modes."""
    if model not in {"auto/chat:free", "auto/coding:free", "auto/reasoning:free"}:
        raise ValueError("choose a FreeAI Auto model")
    return _provider(
        name,
        "https://www.freeai.com/api/v1",
        api_key,
        model,
        ProviderCapabilities(max_context_tokens=128_000),
        **kwargs,
    )

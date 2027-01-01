"""Model providers.

Two are built in:

* :class:`MockProvider` - offline, deterministic, driven by ``mock_output`` in
  the suite / case. Use it to test prompts and assertions in CI without keys.
* :class:`OpenAICompatibleProvider` - any ``/chat/completions`` endpoint
  (OpenAI, a gateway, a local server such as vLLM or Ollama) over plain
  :mod:`urllib`, configured through ``OPENAI_API_KEY`` and ``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class ProviderError(RuntimeError):
    """Raised when a provider cannot be reached or returns an unusable answer.

    ``status_code`` carries the HTTP status when the failure came from the
    endpoint, ``retryable`` forces the retry decision for non-HTTP failures
    (a network timeout is transient, a malformed response is not). ``attempts``
    is filled in by :func:`call_with_retries` with the number of attempts made
    before giving up.
    """

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.attempts: int | None = None


def is_retryable(exc: BaseException) -> bool:
    """Whether a provider failure is worth another attempt.

    Rate limits (429), 5xx and network-level failures are transient. Client
    errors such as 400/401/403 mean the request itself is wrong, so retrying
    only wastes time and money. Unknown failures are treated as permanent.
    """
    if not isinstance(exc, ProviderError):
        return False
    if exc.retryable is not None:
        return exc.retryable
    if exc.status_code is not None:
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def call_with_retries(
    provider: Any,
    prompt: str,
    *,
    case: dict[str, Any] | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    retries: int = 3,
    backoff: float = 0.5,
    max_backoff: float = 8.0,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> tuple[Completion, int]:
    """Call ``provider.complete`` with exponential backoff and jitter.

    Returns ``(completion, attempts)``. Non-retryable failures (see
    :func:`is_retryable`) are raised immediately; transient ones are retried up
    to ``retries`` extra times, sleeping ``backoff * 2**(n-1)`` seconds (capped
    at ``max_backoff``, scaled by a jitter factor in ``[0.5, 1.0]``) between
    attempts. When the budget is spent the last :class:`ProviderError` is
    re-raised with its ``attempts`` attribute set.
    """
    source = rng or random
    attempts = 0
    while True:
        attempts += 1
        try:
            return provider.complete(prompt, case=case, model=model, temperature=temperature), attempts
        except ProviderError as exc:
            if attempts > retries or not is_retryable(exc):
                exc.attempts = attempts
                raise
            delay = min(max_backoff, backoff * (2 ** (attempts - 1)))
            sleep(delay * (0.5 + source.random() / 2))


@dataclass
class Completion:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class MockProvider:
    """Deterministic provider for offline runs.

    Resolution order for the answer: ``case["mock_output"]``, then the
    suite-level ``mock_response``, then ``[mock:<hash of the rendered prompt>]``.
    """

    name = "mock"

    def __init__(self, default_response: str | None = None) -> None:
        self.default_response = default_response

    def complete(
        self,
        prompt: str,
        *,
        case: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> Completion:
        case = case or {}
        if case.get("mock_output") is not None:
            return Completion(str(case["mock_output"]))
        if self.default_response is not None:
            return Completion(str(self.default_response))
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        return Completion(f"[mock:{digest}]")


class OpenAICompatibleProvider:
    """Minimal client for ``POST {base_url}/chat/completions``."""

    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        self.timeout = timeout
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set (or pass --api-key)")

    def complete(
        self,
        prompt: str,
        *,
        case: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float = 0.0,
    ) -> Completion:
        payload = {
            "model": model or self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise ProviderError(f"HTTP {exc.code} from {self.base_url}: {body}", status_code=exc.code) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"request to {self.base_url} failed: {exc}", retryable=True) from exc
        except ValueError as exc:
            raise ProviderError(f"request to {self.base_url} failed: {exc}", retryable=False) from exc

        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected response from {self.base_url}: {str(data)[:200]}", retryable=False) from exc
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )


def build_provider(name: str, *, model: str | None = None, suite_default_response: str | None = None) -> Any:
    """Create a provider from a CLI name (``mock`` or ``openai``)."""
    if name == "mock":
        return MockProvider(suite_default_response)
    if name == "openai":
        return OpenAICompatibleProvider(model or "gpt-4o-mini")
    raise ProviderError(f"unknown provider: {name!r}")

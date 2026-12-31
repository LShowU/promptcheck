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
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class ProviderError(RuntimeError):
    """Raised when a provider cannot be reached or returns an unusable answer."""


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
            raise ProviderError(f"HTTP {exc.code} from {self.base_url}: {body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise ProviderError(f"request to {self.base_url} failed: {exc}") from exc

        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected response from {self.base_url}: {str(data)[:200]}") from exc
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

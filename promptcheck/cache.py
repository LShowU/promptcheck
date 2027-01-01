"""On-disk response cache keyed by provider, model, temperature and prompt."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from .providers import Completion

CACHE_VERSION = 1


class ResponseCache:
    """JSON file mapping a request fingerprint to the completion that answered it.

    The key is the tuple ``(provider, model, temperature, rendered prompt)`` so
    a cache hit can only replay an answer that the same request would produce.
    Only the provider's answer (text + token usage) is stored, never the
    assertion outcome: assertions are re-evaluated on every run, so a cached
    output can never hide a regression.
    """

    def __init__(self, path: str | Path, *, enabled: bool = True) -> None:
        self.path = Path(path)
        self.enabled = enabled
        self._entries: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._lock = threading.Lock()
        if enabled:
            self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return  # unreadable or corrupt cache: start fresh instead of failing the run
        entries = data.get("entries") if isinstance(data, dict) else None
        if isinstance(entries, dict):
            self._entries = {
                key: value
                for key, value in entries.items()
                if isinstance(value, dict) and isinstance(value.get("text"), str)
            }

    @staticmethod
    def key(*, provider: str, model: str | None, temperature: float, prompt: str) -> str:
        """Stable fingerprint of one provider request."""
        payload = json.dumps(
            [provider, model or "", float(temperature), prompt],
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Completion | None:
        """Return the cached completion for ``key``, or ``None`` on a miss."""
        if not self.enabled:
            return None
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            return None
        return Completion(
            text=entry["text"],
            prompt_tokens=entry.get("prompt_tokens"),
            completion_tokens=entry.get("completion_tokens"),
        )

    def put(self, key: str, completion: Completion) -> None:
        """Remember a successful completion for later runs."""
        if not self.enabled:
            return
        with self._lock:
            self._entries[key] = {
                "text": completion.text,
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
            }
            self._dirty = True

    def save(self) -> None:
        """Write the cache to disk atomically (a no-op when nothing changed)."""
        if not self.enabled or not self._dirty:
            return
        with self._lock:
            payload = {"version": CACHE_VERSION, "entries": self._entries}
            self._dirty = False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

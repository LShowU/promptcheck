"""``{{ variable }}`` prompt template rendering."""

from __future__ import annotations

import json
import re
from typing import Any

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\}\}")
_MISSING = object()


class MissingVariable(KeyError):
    """Raised when a template placeholder has no value in the case variables."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name

    def __str__(self) -> str:
        return f"missing variable: {self.name}"


def find_variables(template: str) -> list[str]:
    """Return placeholder names in order of first appearance (duplicates removed)."""
    seen: list[str] = []
    for match in _PLACEHOLDER.finditer(template):
        name = match.group(1)
        if name not in seen:
            seen.append(name)
    return seen


def render(template: str, variables: dict[str, Any] | None = None) -> str:
    """Replace ``{{ name }}`` / ``{{ a.b }}`` placeholders with stringified values.

    Values are inserted verbatim (no escaping). Non-string values are rendered
    as JSON for containers, ``true`` / ``false`` for booleans and ``""`` for
    ``None``. Anything that is not a placeholder is left untouched.
    """
    values = variables or {}

    def replace(match: re.Match[str]) -> str:
        value = _lookup(values, match.group(1))
        if value is _MISSING:
            raise MissingVariable(match.group(1))
        return _stringify(value)

    return _PLACEHOLDER.sub(replace, template)


def _lookup(values: dict[str, Any], dotted: str) -> Any:
    current: Any = values
    for part in dotted.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return _MISSING
    return current


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)

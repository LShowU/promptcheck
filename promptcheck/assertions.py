"""Output assertions for golden-case prompt tests.

An assertion is a small dict::

    {"type": "contains", "value": "refund"}
    {"type": "regex", "value": "within \\d+ days"}
    {"type": "json_valid", "schema": {...}}      # schema is optional

Every handler returns ``(ok, detail)``; ``detail`` explains a failure in plain
words and is empty for a pass.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .jsonschema_lite import validate

Handler = Callable[[dict, str], tuple[bool, str]]


@dataclass(frozen=True)
class AssertionResult:
    type: str
    ok: bool
    detail: str = ""


def _contains(spec: dict, output: str) -> tuple[bool, str]:
    needle = _text(spec["value"])
    ok = needle in output
    return ok, "" if ok else f"expected output to contain {needle!r}"


def _not_contains(spec: dict, output: str) -> tuple[bool, str]:
    needle = _text(spec["value"])
    ok = needle not in output
    return ok, "" if ok else f"expected output not to contain {needle!r}"


def _regex(spec: dict, output: str) -> tuple[bool, str]:
    pattern = _text(spec["value"])
    ok = re.search(pattern, output, re.MULTILINE) is not None
    return ok, "" if ok else f"expected output to match /{pattern}/"


def _not_regex(spec: dict, output: str) -> tuple[bool, str]:
    pattern = _text(spec["value"])
    ok = re.search(pattern, output, re.MULTILINE) is None
    return ok, "" if ok else f"expected output not to match /{pattern}/"


def _equals(spec: dict, output: str) -> tuple[bool, str]:
    expected = _text(spec["value"])
    ok = output.strip() == expected.strip()
    return ok, "" if ok else f"expected {expected!r}, got {output.strip()[:120]!r}"


def _starts_with(spec: dict, output: str) -> tuple[bool, str]:
    prefix = _text(spec["value"])
    ok = output.strip().startswith(prefix)
    return ok, "" if ok else f"expected output to start with {prefix!r}"


def _ends_with(spec: dict, output: str) -> tuple[bool, str]:
    suffix = _text(spec["value"])
    ok = output.strip().endswith(suffix)
    return ok, "" if ok else f"expected output to end with {suffix!r}"


def _max_chars(spec: dict, output: str) -> tuple[bool, str]:
    limit = int(spec["value"])
    ok = len(output) <= limit
    return ok, "" if ok else f"output is {len(output)} characters, limit is {limit}"


def _min_chars(spec: dict, output: str) -> tuple[bool, str]:
    limit = int(spec["value"])
    ok = len(output) >= limit
    return ok, "" if ok else f"output is {len(output)} characters, minimum is {limit}"


def _json_valid(spec: dict, output: str) -> tuple[bool, str]:
    try:
        parsed = json.loads(output.strip())
    except (json.JSONDecodeError, ValueError) as exc:
        return False, f"output is not valid JSON: {exc}"
    schema = spec.get("schema")
    if schema is None:
        return True, ""
    errors = validate(parsed, schema)
    if errors:
        shown = "; ".join(errors[:3])
        more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
        return False, f"JSON does not match schema: {shown}{more}"
    return True, ""


def _json_schema(spec: dict, output: str) -> tuple[bool, str]:
    if "schema" not in spec:
        raise ValueError("json_schema assertion requires a 'schema'")
    return _json_valid(spec, output)


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    raise ValueError(f"expected a string value, got {type(value).__name__}")


_HANDLERS: dict[str, Handler] = {
    "contains": _contains,
    "not_contains": _not_contains,
    "regex": _regex,
    "not_regex": _not_regex,
    "equals": _equals,
    "starts_with": _starts_with,
    "ends_with": _ends_with,
    "max_chars": _max_chars,
    "min_chars": _min_chars,
    "json_valid": _json_valid,
    "json_schema": _json_schema,
}

SUPPORTED_TYPES = tuple(sorted(_HANDLERS))


def evaluate(assertion: dict, output: str) -> AssertionResult:
    """Evaluate a single assertion dict against ``output``. Never raises."""
    if not isinstance(assertion, dict):
        return AssertionResult("<invalid>", False, "assertion must be an object like {\"type\": \"contains\", \"value\": ...}")
    kind = assertion.get("type", "")
    handler = _HANDLERS.get(kind) if isinstance(kind, str) else None
    if handler is None:
        return AssertionResult(str(kind) or "<missing>", False, f"unknown assertion type: {kind!r}")
    try:
        ok, detail = handler(assertion, output)
    except (KeyError, TypeError, ValueError, re.error) as exc:
        return AssertionResult(kind, False, f"invalid assertion: {exc}")
    return AssertionResult(kind, bool(ok), detail)


def evaluate_all(assertions: list[dict] | None, output: str) -> list[AssertionResult]:
    return [evaluate(assertion, output) for assertion in (assertions or [])]

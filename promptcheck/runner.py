"""Suite loading, execution and per-case result models."""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .assertions import AssertionResult, evaluate_all
from .cache import ResponseCache
from .providers import Completion, ProviderError, call_with_retries
from .template import MissingVariable, render


class SuiteError(ValueError):
    """Raised when a suite file is missing or malformed."""


@dataclass
class Suite:
    name: str
    prompt_template: str
    cases: list[dict[str, Any]]
    model: str | None = None
    temperature: float = 0.0
    mock_response: str | None = None
    pricing: dict[str, float] | None = None
    provider: str = "mock"
    path: Path | None = None


def load_suite(path: str | Path) -> Suite:
    suite_path = Path(path)
    if not suite_path.is_file():
        raise SuiteError(f"suite file not found: {suite_path}")
    try:
        data = json.loads(suite_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SuiteError(f"{suite_path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise SuiteError("suite must be a JSON object")

    prompt_ref = data.get("prompt")
    if not isinstance(prompt_ref, str) or not prompt_ref:
        raise SuiteError("suite is missing the 'prompt' field (path to the prompt template, relative to the suite file)")
    prompt_path = (suite_path.parent / prompt_ref).resolve()
    if not prompt_path.is_file():
        raise SuiteError(f"prompt template not found: {prompt_path}")

    raw_cases = data.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise SuiteError("suite needs a non-empty 'cases' list")
    seen: set[str] = set()
    cases: list[dict[str, Any]] = []
    for index, raw_case in enumerate(raw_cases):
        if not isinstance(raw_case, dict) or not raw_case.get("id"):
            raise SuiteError(f"case #{index} is missing an 'id'")
        case_id = str(raw_case["id"])
        if case_id in seen:
            raise SuiteError(f"duplicate case id: {case_id!r}")
        seen.add(case_id)
        raw_vars = raw_case.get("vars") or {}
        if not isinstance(raw_vars, dict):
            raise SuiteError(f"case {case_id!r}: 'vars' must be an object")
        raw_assertions = raw_case.get("assert") or []
        if not isinstance(raw_assertions, list):
            raise SuiteError(f"case {case_id!r}: 'assert' must be a list")
        case = dict(raw_case)
        case["id"] = case_id
        case["vars"] = dict(raw_vars)
        case["assert"] = list(raw_assertions)
        cases.append(case)

    pricing = data.get("pricing")
    if pricing is not None and not isinstance(pricing, dict):
        raise SuiteError("'pricing' must be an object like {\"input_per_mtok\": 0.15, \"output_per_mtok\": 0.6}")

    return Suite(
        name=str(data.get("name") or suite_path.stem),
        prompt_template=prompt_path.read_text(encoding="utf-8"),
        cases=cases,
        model=data.get("model"),
        temperature=float(data.get("temperature", 0.0)),
        mock_response=data.get("mock_response"),
        pricing=pricing,
        provider=str(data.get("provider") or "mock"),
        path=suite_path,
    )


@dataclass
class CaseResult:
    id: str
    passed: bool
    assertions: list[AssertionResult] = field(default_factory=list)
    output: str = ""
    error: str | None = None
    prompt_chars: int = 0
    output_chars: int = 0
    est_prompt_tokens: int = 0
    est_completion_tokens: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float = 0.0
    attempts: int = 1
    cached: bool = False

    @property
    def retries(self) -> int:
        """How many times the provider call was retried beyond the first attempt."""
        return max(0, self.attempts - 1)


@dataclass
class RunResult:
    suite_name: str
    provider: str
    model: str | None
    started_at: str
    results: list[CaseResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed_count(self) -> int:
        return self.total - self.passed_count

    @property
    def pass_rate(self) -> float:
        return self.passed_count / self.total if self.total else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return sum(r.latency_ms for r in self.results) / self.total if self.total else 0.0

    @property
    def total_cost_usd(self) -> float | None:
        costs = [r.cost_usd for r in self.results if r.cost_usd is not None]
        return sum(costs) if costs else None

    @property
    def cached_count(self) -> int:
        return sum(1 for r in self.results if r.cached)


def estimate_tokens(text: str) -> int:
    """Cheap offline estimate (~4 characters per token) used when a provider reports no usage."""
    return (len(text) + 3) // 4 if text else 0


def _cost(pricing: dict[str, float] | None, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    if not pricing:
        return None
    return (
        (prompt_tokens or 0) / 1_000_000 * float(pricing.get("input_per_mtok", 0.0))
        + (completion_tokens or 0) / 1_000_000 * float(pricing.get("output_per_mtok", 0.0))
    )


def _provider_name(provider: Any) -> str:
    return getattr(provider, "name", type(provider).__name__)


def _run_case(
    suite: Suite,
    provider: Any,
    case: dict[str, Any],
    *,
    model: str | None,
    temperature: float,
    retries: int,
    backoff: float,
    max_backoff: float,
    cache: ResponseCache | None,
    sleep: Callable[[float], None],
    rng: random.Random | None,
) -> CaseResult:
    """Render one case, call the provider (retrying transient failures) and assert."""
    case_id = case["id"]
    started = time.perf_counter()
    try:
        prompt = render(suite.prompt_template, case.get("vars") or {})
    except MissingVariable as exc:
        return CaseResult(id=case_id, passed=False, error=str(exc))

    cache_key: str | None = None
    cached_completion: Completion | None = None
    if cache is not None:
        cache_key = ResponseCache.key(
            provider=_provider_name(provider),
            model=model,
            temperature=temperature,
            prompt=prompt,
        )
        cached_completion = cache.get(cache_key)

    attempts = 0
    cached = cached_completion is not None
    if cached_completion is not None:
        completion = cached_completion
    else:
        try:
            completion, attempts = call_with_retries(
                provider,
                prompt,
                case=case,
                model=model,
                temperature=temperature,
                retries=retries,
                backoff=backoff,
                max_backoff=max_backoff,
                sleep=sleep,
                rng=rng,
            )
        except ProviderError as exc:
            return CaseResult(
                id=case_id,
                passed=False,
                error=str(exc),
                prompt_chars=len(prompt),
                est_prompt_tokens=estimate_tokens(prompt),
                latency_ms=(time.perf_counter() - started) * 1000,
                attempts=getattr(exc, "attempts", None) or 1,
            )
        except Exception as exc:  # one broken provider must never abort the whole suite
            return CaseResult(
                id=case_id,
                passed=False,
                error=f"{type(exc).__name__}: {exc}",
                prompt_chars=len(prompt),
                est_prompt_tokens=estimate_tokens(prompt),
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        if cache is not None and cache_key is not None:
            cache.put(cache_key, completion)

    latency_ms = (time.perf_counter() - started) * 1000
    output = completion.text
    assertion_results = evaluate_all(case.get("assert") or [], output)
    est_prompt = estimate_tokens(prompt)
    est_completion = estimate_tokens(output)
    return CaseResult(
        id=case_id,
        passed=all(a.ok for a in assertion_results),
        assertions=assertion_results,
        output=output,
        prompt_chars=len(prompt),
        output_chars=len(output),
        est_prompt_tokens=est_prompt,
        est_completion_tokens=est_completion,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        cost_usd=_cost(
            suite.pricing,
            completion.prompt_tokens if completion.prompt_tokens is not None else est_prompt,
            completion.completion_tokens if completion.completion_tokens is not None else est_completion,
        ),
        latency_ms=latency_ms,
        attempts=attempts,
        cached=cached,
    )


def run_suite(
    suite: Suite,
    provider: Any,
    *,
    model: str | None = None,
    temperature: float | None = None,
    jobs: int = 1,
    retries: int = 3,
    backoff: float = 0.5,
    max_backoff: float = 8.0,
    cache: ResponseCache | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> RunResult:
    """Render every case, call the provider, evaluate assertions and collect results.

    Provider failures and missing template variables fail the affected case
    instead of aborting the run, so one broken case never hides the others.
    ``jobs`` > 1 runs the cases on a thread pool; results are always returned in
    suite order regardless of completion order. Transient provider failures
    (rate limits, 5xx, network errors) are retried up to ``retries`` extra times
    with exponential backoff plus jitter. When ``cache`` is given, a completion
    is looked up by ``(provider, model, temperature, rendered prompt)`` first;
    a hit is marked on the case result and the provider is not called. The cache
    only stores outputs, so assertions are always re-evaluated.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be >= 1, got {jobs}")
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")

    effective_model = model or suite.model
    effective_temperature = suite.temperature if temperature is None else temperature
    options = dict(
        model=effective_model,
        temperature=effective_temperature,
        retries=retries,
        backoff=backoff,
        max_backoff=max_backoff,
        cache=cache,
        sleep=sleep,
        rng=rng,
    )

    if jobs == 1:
        results = [_run_case(suite, provider, case, **options) for case in suite.cases]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = [executor.submit(_run_case, suite, provider, case, **options) for case in suite.cases]
            results = []
            for case, future in zip(suite.cases, futures):
                try:
                    results.append(future.result())
                except Exception as exc:  # a worker crash must not lose the other cases
                    results.append(
                        CaseResult(id=case["id"], passed=False, error=f"{type(exc).__name__}: {exc}")
                    )

    if cache is not None:
        cache.save()

    return RunResult(
        suite_name=suite.name,
        provider=_provider_name(provider),
        model=effective_model,
        started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        results=results,
    )

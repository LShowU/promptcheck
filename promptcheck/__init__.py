"""promptcheck: golden-case regression tests for LLM prompts."""

from .assertions import AssertionResult, evaluate, evaluate_all
from .baseline import BaselineDiff, compare_baseline, load_baseline, save_baseline, snapshot
from .cache import ResponseCache
from .providers import (
    Completion,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    build_provider,
    call_with_retries,
    is_retryable,
)
from .report import render_markdown, render_text, to_dict, to_json
from .runner import CaseResult, RunResult, Suite, SuiteError, load_suite, run_suite
from .template import MissingVariable, find_variables, render

__version__ = "0.1.0"

__all__ = [
    "AssertionResult",
    "BaselineDiff",
    "CaseResult",
    "Completion",
    "MissingVariable",
    "MockProvider",
    "OpenAICompatibleProvider",
    "ProviderError",
    "ResponseCache",
    "RunResult",
    "Suite",
    "SuiteError",
    "__version__",
    "build_provider",
    "call_with_retries",
    "compare_baseline",
    "evaluate",
    "evaluate_all",
    "find_variables",
    "is_retryable",
    "load_baseline",
    "load_suite",
    "render",
    "render_markdown",
    "render_text",
    "run_suite",
    "save_baseline",
    "snapshot",
    "to_dict",
    "to_json",
]

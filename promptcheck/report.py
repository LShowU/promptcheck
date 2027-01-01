"""Text, Markdown and JSON reports for a run (and an optional baseline diff)."""

from __future__ import annotations

import json
import re

from .baseline import BaselineDiff
from .runner import RunResult

_BACKTICKS = re.compile(r"`+")


def _fence(content: str) -> str:
    longest = max((len(m.group(0)) for m in _BACKTICKS.finditer(content)), default=0)
    return "`" * max(3, longest + 1)


def _excerpt(text: str, limit: int = 500) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ...[truncated]"


def _fmt_cost(cost: float) -> str:
    """Format small dollar amounts without losing them to rounding (``$0.00004``)."""
    return "$" + f"{cost:.6f}".rstrip("0").rstrip(".")


def _diff_line(diff: BaselineDiff) -> str:
    parts = [
        f"{len(diff.regressions)} regression(s)",
        f"{len(diff.fixed)} fixed",
        f"{len(diff.changed_outputs)} changed output(s)",
        f"{len(diff.new_cases)} new case(s)",
    ]
    if diff.removed_cases:
        parts.append(f"{len(diff.removed_cases)} removed case(s)")
    return "baseline: " + ", ".join(parts)


def render_text(run: RunResult, diff: BaselineDiff | None = None) -> str:
    lines = [f"promptcheck: {run.suite_name}"]
    header = f"provider: {run.provider}" + (f" ({run.model})" if run.model else "")
    lines += [header, ""]
    for result in run.results:
        status = "PASS" if result.passed else "FAIL"
        suffix = f"  ({result.latency_ms:.0f} ms)" if result.latency_ms else ""
        if result.retries:
            suffix += f"  ({result.retries} retry(s))"
        if result.cached:
            suffix += "  (cached)"
        lines.append(f"{status}  {result.id}{suffix}")
        if not result.passed:
            if result.error:
                lines.append(f"      error: {result.error}")
            for assertion in result.assertions:
                if not assertion.ok:
                    lines.append(f"      {assertion.type}: {assertion.detail}")
    lines.append("")
    summary = f"{run.passed_count}/{run.total} passed, {run.failed_count} failed, avg {run.avg_latency_ms:.0f} ms"
    if run.total_cost_usd is not None:
        summary += f", estimated cost {_fmt_cost(run.total_cost_usd)}"
    lines.append(summary)
    if diff is not None:
        lines.append(_diff_line(diff))
        for case_id in diff.regressions:
            lines.append(f"  REGRESSION  {case_id}")
        for case_id in diff.fixed:
            lines.append(f"  FIXED       {case_id}")
        for case_id in diff.changed_outputs:
            lines.append(f"  CHANGED     {case_id}")
    return "\n".join(lines).rstrip() + "\n"


def render_markdown(run: RunResult, diff: BaselineDiff | None = None) -> str:
    lines = [f"# promptcheck report: {run.suite_name}", ""]
    lines.append(f"- Provider: `{run.provider}`" + (f" (model `{run.model}`)" if run.model else ""))
    lines.append(f"- Result: **{run.passed_count}/{run.total} passed**, {run.failed_count} failed")
    lines.append(f"- Avg latency: {run.avg_latency_ms:.0f} ms")
    if run.total_cost_usd is not None:
        lines.append(f"- Estimated cost: {_fmt_cost(run.total_cost_usd)}")
    lines.append("")

    if diff is not None:
        lines += ["## Baseline comparison", ""]
        lines.append(
            f"- Regressions: {len(diff.regressions)} | Fixed: {len(diff.fixed)} | "
            f"Output changed: {len(diff.changed_outputs)} | New: {len(diff.new_cases)} | Removed: {len(diff.removed_cases)}"
        )
        lines.append("")
        if diff.regressions:
            lines += ["### Regressions", ""] + [f"- `{case_id}`" for case_id in diff.regressions] + [""]
        if diff.fixed:
            lines += ["### Fixed", ""] + [f"- `{case_id}`" for case_id in diff.fixed] + [""]

    failures = [r for r in run.results if not r.passed]
    if failures:
        lines += [f"## Failures ({len(failures)})", ""]
        for result in failures:
            lines += [f"### `{result.id}`", ""]
            if result.error:
                lines.append(f"- error: {result.error}")
            for assertion in result.assertions:
                if not assertion.ok:
                    lines.append(f"- `{assertion.type}`: {assertion.detail}")
            if result.output:
                fence = _fence(result.output)
                lines += ["", "Output:", "", f"{fence}text", _excerpt(result.output), fence]
            lines.append("")
    else:
        lines += ["All cases passed.", ""]

    if diff is not None and diff.changed_outputs:
        lines += ["## Output changes", ""] + [f"- `{case_id}`" for case_id in diff.changed_outputs] + [""]
    return "\n".join(lines).rstrip() + "\n"


def to_dict(run: RunResult, diff: BaselineDiff | None = None) -> dict:
    data = {
        "suite": run.suite_name,
        "provider": run.provider,
        "model": run.model,
        "started_at": run.started_at,
        "summary": {
            "total": run.total,
            "passed": run.passed_count,
            "failed": run.failed_count,
            "pass_rate": round(run.pass_rate, 4),
            "avg_latency_ms": round(run.avg_latency_ms, 3),
            "cost_usd": None if run.total_cost_usd is None else round(run.total_cost_usd, 8),
        },
        "cases": [
            {
                "id": r.id,
                "passed": r.passed,
                "error": r.error,
                "output": r.output,
                "assertions": [{"type": a.type, "ok": a.ok, "detail": a.detail} for a in r.assertions],
                "latency_ms": round(r.latency_ms, 3),
                "prompt_chars": r.prompt_chars,
                "output_chars": r.output_chars,
                "est_prompt_tokens": r.est_prompt_tokens,
                "est_completion_tokens": r.est_completion_tokens,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "cost_usd": r.cost_usd,
            }
            for r in run.results
        ],
        "baseline": None
        if diff is None
        else {
            "regressions": list(diff.regressions),
            "fixed": list(diff.fixed),
            "changed_outputs": list(diff.changed_outputs),
            "new_cases": list(diff.new_cases),
            "removed_cases": list(diff.removed_cases),
        },
    }
    return data


def to_json(run: RunResult, diff: BaselineDiff | None = None) -> str:
    return json.dumps(to_dict(run, diff), indent=2, ensure_ascii=False) + "\n"

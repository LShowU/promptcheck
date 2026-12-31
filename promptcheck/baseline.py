"""Baseline snapshots and regression detection between runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .runner import RunResult


@dataclass
class BaselineDiff:
    regressions: list[str] = field(default_factory=list)  # passed before, failing now
    fixed: list[str] = field(default_factory=list)  # failing before, passing now
    changed_outputs: list[str] = field(default_factory=list)  # passing in both, text differs
    new_cases: list[str] = field(default_factory=list)
    removed_cases: list[str] = field(default_factory=list)

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressions)


def snapshot(run: RunResult) -> dict:
    """JSON-serialisable snapshot of a run."""
    return {
        "suite": run.suite_name,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provider": run.provider,
        "model": run.model,
        "cases": {
            r.id: {
                "passed": r.passed,
                "output": r.output,
                "assertions": [a.ok for a in r.assertions],
            }
            for r in run.results
        },
    }


def save_baseline(path: str | Path, run: RunResult) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(snapshot(run), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_baseline(path: str | Path) -> dict:
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"baseline is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("cases"), dict):
        raise ValueError("baseline is missing a 'cases' object")
    return data


def compare_baseline(baseline: dict, run: RunResult) -> BaselineDiff:
    """Classify every current case against the baseline snapshot."""
    previous = baseline.get("cases", {})
    diff = BaselineDiff()
    current_ids = set()
    for result in run.results:
        current_ids.add(result.id)
        if result.id not in previous:
            diff.new_cases.append(result.id)
            continue
        before = previous[result.id] or {}
        was_passed = bool(before.get("passed"))
        if was_passed and not result.passed:
            diff.regressions.append(result.id)
        elif not was_passed and result.passed:
            diff.fixed.append(result.id)
        elif result.passed and before.get("output") != result.output:
            diff.changed_outputs.append(result.id)
    diff.removed_cases = [case_id for case_id in previous if case_id not in current_ids]
    return diff

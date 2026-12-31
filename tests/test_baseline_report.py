import json
import tempfile
import unittest
from pathlib import Path

from promptcheck.assertions import AssertionResult
from promptcheck.baseline import BaselineDiff, compare_baseline, load_baseline, save_baseline, snapshot
from promptcheck.report import render_markdown, render_text, to_dict, to_json
from promptcheck.runner import CaseResult, RunResult


def make_run(spec, *, model="gpt-test", provider="mock") -> RunResult:
    results = [
        CaseResult(id=case_id, passed=passed, output=output, assertions=assertions or [])
        for case_id, passed, output, assertions in spec
    ]
    return RunResult(suite_name="demo-suite", provider=provider, model=model, started_at="2026-12-31T00:00:00+00:00", results=results)


class BaselineIoTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_snapshot_shape(self):
        run = make_run([("a", True, "out-a", [AssertionResult("contains", True)]), ("b", False, "out-b", [AssertionResult("contains", False, "x")])])
        snap = snapshot(run)
        self.assertEqual(snap["suite"], "demo-suite")
        self.assertEqual(snap["provider"], "mock")
        self.assertEqual(snap["model"], "gpt-test")
        self.assertIn("saved_at", snap)
        self.assertEqual(snap["cases"]["a"], {"passed": True, "output": "out-a", "assertions": [True]})
        self.assertEqual(snap["cases"]["b"], {"passed": False, "output": "out-b", "assertions": [False]})

    def test_save_and_load_roundtrip_creates_parent_dirs(self):
        run = make_run([("a", True, "out-a", [])])
        target = self.dir / "nested" / "baseline.json"
        saved = save_baseline(target, run)
        self.assertEqual(saved, target)
        self.assertTrue(target.is_file())
        loaded = load_baseline(target)
        self.assertEqual(loaded["cases"]["a"]["output"], "out-a")
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["cases"]["a"]["passed"], True)

    def test_load_errors(self):
        bad = self.dir / "bad.json"
        bad.write_text("{oops", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_baseline(bad)
        bad.write_text('{"suite": "x"}', encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            load_baseline(bad)
        self.assertIn("cases", str(ctx.exception))
        bad.write_text('{"cases": []}', encoding="utf-8")
        with self.assertRaises(ValueError):
            load_baseline(bad)


class CompareBaselineTest(unittest.TestCase):
    BASELINE = {
        "cases": {
            "kept-pass": {"passed": True, "output": "same"},
            "regressed": {"passed": True, "output": "1"},
            "fixed": {"passed": False, "output": "2"},
            "changed": {"passed": True, "output": "old"},
            "removed": {"passed": True, "output": "gone"},
        }
    }

    def test_classification(self):
        run = make_run(
            [
                ("kept-pass", True, "same", []),
                ("regressed", False, "1x", []),
                ("fixed", True, "2", []),
                ("changed", True, "new", []),
                ("brand-new", True, "hi", []),
            ]
        )
        diff = compare_baseline(self.BASELINE, run)
        self.assertEqual(diff.regressions, ["regressed"])
        self.assertEqual(diff.fixed, ["fixed"])
        self.assertEqual(diff.changed_outputs, ["changed"])
        self.assertEqual(diff.new_cases, ["brand-new"])
        self.assertEqual(diff.removed_cases, ["removed"])
        self.assertTrue(diff.has_regressions)

    def test_identical_run_has_no_diff(self):
        run = make_run(
            [
                ("kept-pass", True, "same", []),
                ("regressed", True, "1", []),
                ("fixed", False, "2", []),
                ("changed", True, "old", []),
                ("removed", True, "gone", []),
            ]
        )
        diff = compare_baseline(self.BASELINE, run)
        self.assertEqual((diff.regressions, diff.fixed, diff.changed_outputs, diff.new_cases, diff.removed_cases), ([], [], [], [], []))
        self.assertFalse(diff.has_regressions)

    def test_failing_before_and_after_is_neither_regression_nor_fixed(self):
        run = make_run([("fixed", False, "2-other", [])])
        diff = compare_baseline(self.BASELINE, run)
        self.assertEqual(diff.regressions, [])
        self.assertEqual(diff.fixed, [])
        self.assertEqual(diff.changed_outputs, [])

    def test_empty_baseline_and_null_case_entries(self):
        run = make_run([("a", True, "x", [])])
        diff = compare_baseline({"cases": {}}, run)
        self.assertEqual(diff.new_cases, ["a"])
        diff = compare_baseline({"cases": {"a": None}}, run)
        self.assertEqual(diff.new_cases, [])
        self.assertEqual(diff.fixed, ["a"])  # a null entry counts as "was failing"


class ReportTest(unittest.TestCase):
    def build_run(self):
        run = make_run(
            [
                ("ok-case", True, "fine", [AssertionResult("contains", True)]),
                ("bad-case", False, "no refund here", [AssertionResult("contains", False, "expected output to contain 'refund'"), AssertionResult("json_valid", True)]),
                ("err-case", False, "", []),
            ]
        )
        run.results[0].latency_ms = 12.0
        run.results[1].latency_ms = 8.0
        run.results[0].cost_usd = 0.001
        run.results[1].cost_usd = 0.002
        run.results[2].error = "missing variable: name"
        return run

    def test_text_report(self):
        text = render_text(self.build_run())
        self.assertIn("promptcheck: demo-suite", text)
        self.assertIn("provider: mock (gpt-test)", text)
        self.assertIn("PASS  ok-case", text)
        self.assertIn("FAIL  bad-case", text)
        self.assertIn("contains: expected output to contain 'refund'", text)
        self.assertIn("error: missing variable: name", text)
        self.assertIn("1/3 passed, 2 failed", text)
        self.assertIn("estimated cost $0.003", text)
        self.assertNotIn("$0.0030", text)
        # passing assertions are not listed under failures
        self.assertNotIn("json_valid", text)

    def test_text_report_without_cost_or_diff(self):
        run = make_run([("a", True, "x", [])])
        text = render_text(run)
        self.assertIn("1/1 passed, 0 failed", text)
        self.assertNotIn("estimated cost", text)
        self.assertNotIn("baseline:", text)
        diff = BaselineDiff(regressions=["a"], fixed=[], changed_outputs=["b"], new_cases=["c"], removed_cases=["d"])
        text = render_text(run, diff)
        self.assertIn("baseline: 1 regression(s), 0 fixed, 1 changed output(s), 1 new case(s), 1 removed case(s)", text)
        self.assertIn("REGRESSION  a", text)
        self.assertIn("CHANGED     b", text)

    def test_markdown_report_all_passed(self):
        run = make_run([("a", True, "x", [])])
        md = render_markdown(run)
        self.assertTrue(md.startswith("# promptcheck report: demo-suite\n"))
        self.assertIn("- Provider: `mock` (model `gpt-test`)", md)
        self.assertIn("**1/1 passed**, 0 failed", md)
        self.assertIn("All cases passed.", md)
        self.assertNotIn("## Failures", md)

    def test_markdown_report_failures_and_diff(self):
        run = self.build_run()
        diff = BaselineDiff(regressions=["bad-case"], fixed=["old-case"], changed_outputs=["ok-case"], new_cases=["err-case"])
        md = render_markdown(run, diff)
        self.assertIn("## Baseline comparison", md)
        self.assertIn("### Regressions", md)
        self.assertIn("- `bad-case`", md)
        self.assertIn("### Fixed", md)
        self.assertIn("## Failures (2)", md)
        self.assertIn("### `bad-case`", md)
        self.assertIn("- `contains`: expected output to contain 'refund'", md)
        self.assertIn("- error: missing variable: name", md)
        self.assertIn("```text", md)
        self.assertIn("no refund here", md)
        self.assertIn("## Output changes", md)
        self.assertIn("- `ok-case`", md)

    def test_markdown_uses_longer_fence_for_backtick_output(self):
        run = make_run([("fenced", False, "before ```code``` after", [AssertionResult("contains", False, "nope")])])
        md = render_markdown(run)
        self.assertIn("````text", md)

    def test_markdown_excerpt_is_truncated(self):
        run = make_run([("long", False, "x" * 800, [AssertionResult("contains", False, "nope")])])
        md = render_markdown(run)
        self.assertIn("...[truncated]", md)
        self.assertNotIn("x" * 600, md)

    def test_to_dict_and_json(self):
        run = self.build_run()
        data = to_dict(run)
        self.assertEqual(data["suite"], "demo-suite")
        self.assertEqual(data["summary"]["total"], 3)
        self.assertEqual(data["summary"]["passed"], 1)
        self.assertEqual(data["summary"]["failed"], 2)
        self.assertAlmostEqual(data["summary"]["pass_rate"], 0.3333)
        self.assertAlmostEqual(data["summary"]["cost_usd"], 0.003)
        self.assertIsNone(data["baseline"])
        bad = next(c for c in data["cases"] if c["id"] == "bad-case")
        self.assertEqual(bad["assertions"], [
            {"type": "contains", "ok": False, "detail": "expected output to contain 'refund'"},
            {"type": "json_valid", "ok": True, "detail": ""},
        ])
        err = next(c for c in data["cases"] if c["id"] == "err-case")
        self.assertEqual(err["error"], "missing variable: name")
        parsed = json.loads(to_json(run))
        self.assertEqual(parsed, data)
        with_diff = to_dict(run, BaselineDiff(regressions=["bad-case"], fixed=[], changed_outputs=[], new_cases=["x"], removed_cases=[]))
        self.assertEqual(with_diff["baseline"]["regressions"], ["bad-case"])
        self.assertEqual(with_diff["baseline"]["new_cases"], ["x"])


if __name__ == "__main__":
    unittest.main()

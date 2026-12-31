"""End-to-end CLI tests for promptcheck."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class PromptcheckCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_cli(self, *args: str, cwd: Path | None = None, remove_env: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        for key in remove_env:
            env.pop(key, None)
        return subprocess.run(
            [sys.executable, "-m", "promptcheck", *args],
            cwd=cwd or self.dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

    def write_suite(self, cases: list, prompt: str = "Hello {{ name }}", **extra) -> Path:
        (self.dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        data = {"name": "tmp-suite", "prompt": "prompt.txt", "cases": cases}
        data.update(extra)
        path = self.dir / "cases.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    # ------------------------------------------------------------------ example suite
    def test_example_suite_passes_offline(self):
        res = self.run_cli("run", "examples/cases.json", cwd=PROJECT_ROOT)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("promptcheck: support-replies", res.stdout)
        self.assertIn("PASS  refund-in-window", res.stdout)
        self.assertIn("PASS  digital-no-refund", res.stdout)
        self.assertIn("PASS  lost-parcel", res.stdout)
        self.assertIn("3/3 passed, 0 failed", res.stdout)
        self.assertIn("estimated cost $", res.stdout)
        self.assertEqual(res.stderr, "")

    def test_example_markdown_report(self):
        res = self.run_cli("run", "examples/cases.json", "--report", "markdown", cwd=PROJECT_ROOT)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(res.stdout.startswith("# promptcheck report: support-replies\n"))
        self.assertIn("**3/3 passed**, 0 failed", res.stdout)
        self.assertIn("All cases passed.", res.stdout)
        self.assertIn("- Estimated cost: $", res.stdout)

    def test_example_json_report(self):
        res = self.run_cli("run", "examples/cases.json", "--report", "json", cwd=PROJECT_ROOT)
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["suite"], "support-replies")
        self.assertEqual(data["summary"]["total"], 3)
        self.assertEqual(data["summary"]["passed"], 3)
        self.assertEqual(data["summary"]["failed"], 0)
        self.assertIsNone(data["baseline"])
        first = data["cases"][0]
        self.assertEqual(first["id"], "refund-in-window")
        self.assertTrue(first["assertions"][0]["ok"])
        self.assertEqual(first["assertions"][0]["type"], "json_valid")

    def test_output_file(self):
        out = self.dir / "report.md"
        res = self.run_cli("run", "examples/cases.json", "--report", "markdown", "-o", str(out), cwd=PROJECT_ROOT)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout, "")
        self.assertIn("# promptcheck report: support-replies", out.read_text(encoding="utf-8"))
        self.assertIn("wrote report", res.stderr)

    # ------------------------------------------------------------------ failures
    def test_failing_case_exits_with_one(self):
        self.write_suite([{"id": "a", "vars": {"name": "Ada"}, "mock_output": "hi", "assert": [{"type": "contains", "value": "bye"}]}])
        res = self.run_cli("run", "cases.json")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL  a", res.stdout)
        self.assertIn("contains: expected output to contain 'bye'", res.stdout)
        self.assertIn("0/1 passed, 1 failed", res.stdout)

    def test_missing_variable_is_reported(self):
        self.write_suite([{"id": "a", "vars": {}, "mock_output": "hi"}])
        res = self.run_cli("run", "cases.json")
        self.assertEqual(res.returncode, 1)
        self.assertIn("error: missing variable: name", res.stdout)

    # ------------------------------------------------------------------ baselines
    def test_baseline_save_compare_and_regression(self):
        baseline = self.dir / "state" / "baseline.json"
        self.write_suite([{"id": "a", "vars": {"name": "Ada"}, "mock_output": "hi Ada", "assert": [{"type": "contains", "value": "Ada"}]}])

        res = self.run_cli("run", "cases.json", "--baseline", str(baseline), "--save-baseline")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(baseline.is_file())
        self.assertIn("baseline saved", res.stderr)
        self.assertEqual(json.loads(baseline.read_text(encoding="utf-8"))["cases"]["a"]["passed"], True)

        res = self.run_cli("run", "cases.json", "--baseline", str(baseline), "--compare-baseline")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("baseline: 0 regression(s)", res.stdout)

        # the model output changes and now fails the assertion -> regression
        self.write_suite([{"id": "a", "vars": {"name": "Ada"}, "mock_output": "bye", "assert": [{"type": "contains", "value": "Ada"}]}])
        res = self.run_cli("run", "cases.json", "--baseline", str(baseline), "--compare-baseline")
        self.assertEqual(res.returncode, 1)
        self.assertIn("REGRESSION  a", res.stdout)
        self.assertIn("1 regression(s)", res.stdout)

        # updating the baseline accepts the new behaviour
        res = self.run_cli("run", "cases.json", "--baseline", str(baseline), "--save-baseline")
        self.assertEqual(res.returncode, 1)  # still a failing case
        self.assertEqual(json.loads(baseline.read_text(encoding="utf-8"))["cases"]["a"]["passed"], False)

    def test_compare_without_baseline_exits_with_two(self):
        self.write_suite([{"id": "a", "vars": {"name": "Ada"}, "mock_output": "hi"}])
        res = self.run_cli("run", "cases.json", "--baseline", str(self.dir / "missing.json"), "--compare-baseline")
        self.assertEqual(res.returncode, 2)
        self.assertIn("baseline not found", res.stderr)

    def test_json_report_includes_baseline_section(self):
        baseline = self.dir / "baseline.json"
        self.write_suite([{"id": "a", "vars": {"name": "Ada"}, "mock_output": "hi Ada", "assert": [{"type": "contains", "value": "Ada"}]}])
        self.run_cli("run", "cases.json", "--baseline", str(baseline), "--save-baseline")
        self.write_suite([{"id": "a", "vars": {"name": "Ada"}, "mock_output": "bye", "assert": [{"type": "contains", "value": "Ada"}]}])
        res = self.run_cli("run", "cases.json", "--baseline", str(baseline), "--compare-baseline", "--report", "json")
        self.assertEqual(res.returncode, 1)
        data = json.loads(res.stdout)
        self.assertEqual(data["baseline"]["regressions"], ["a"])

    # ------------------------------------------------------------------ errors
    def test_invalid_suite_exits_with_two(self):
        (self.dir / "cases.json").write_text(json.dumps({"cases": [{"id": "a"}]}), encoding="utf-8")
        res = self.run_cli("run", "cases.json")
        self.assertEqual(res.returncode, 2)
        self.assertIn("promptcheck:", res.stderr)
        self.assertIn("prompt", res.stderr)

    def test_missing_suite_file_exits_with_two(self):
        res = self.run_cli("run", "nope.json")
        self.assertEqual(res.returncode, 2)
        self.assertIn("suite file not found", res.stderr)

    def test_openai_without_api_key_exits_with_two(self):
        self.write_suite([{"id": "a", "vars": {"name": "Ada"}}])
        res = self.run_cli("run", "cases.json", "--provider", "openai", remove_env=("OPENAI_API_KEY", "OPENAI_BASE_URL"))
        self.assertEqual(res.returncode, 2)
        self.assertIn("OPENAI_API_KEY", res.stderr)


if __name__ == "__main__":
    unittest.main()

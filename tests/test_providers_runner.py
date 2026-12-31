from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from promptcheck.providers import (
    Completion,
    MockProvider,
    OpenAICompatibleProvider,
    ProviderError,
    build_provider,
)
from promptcheck.runner import SuiteError, estimate_tokens, load_suite, run_suite


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802 (http.server naming)
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path.endswith("/fail/chat/completions"):
            self._send(500, {"error": {"message": "boom"}})
            return
        if self.path.endswith("/weird/chat/completions"):
            self._send(200, {"unexpected": True})
            return
        content = "echo:" + payload["messages"][0]["content"] + "|" + payload["model"]
        self._send(
            200,
            {
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            },
        )

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format, *args):  # noqa: A002
        pass


class MockProviderTest(unittest.TestCase):
    def test_case_output_wins(self):
        provider = MockProvider(default_response="suite default")
        result = provider.complete("prompt", case={"mock_output": "case output"})
        self.assertEqual(result, Completion("case output"))

    def test_suite_default_used_when_case_has_none(self):
        provider = MockProvider(default_response="suite default")
        self.assertEqual(provider.complete("prompt", case={}).text, "suite default")
        self.assertEqual(provider.complete("prompt", case={"mock_output": None}).text, "suite default")

    def test_deterministic_fallback(self):
        provider = MockProvider()
        first = provider.complete("hello prompt")
        second = provider.complete("hello prompt")
        other = provider.complete("different prompt")
        self.assertTrue(first.text.startswith("[mock:"))
        self.assertEqual(first.text, second.text)
        self.assertNotEqual(first.text, other.text)
        self.assertIsNone(first.prompt_tokens)
        self.assertIsNone(first.completion_tokens)


class OpenAICompatibleProviderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def provider(self, prefix: str = "v1") -> OpenAICompatibleProvider:
        return OpenAICompatibleProvider("test-model", base_url=f"http://127.0.0.1:{self.port}/{prefix}", api_key="secret", timeout=5)

    def test_successful_completion_parses_text_and_usage(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            completion = self.provider().complete("hi there", model="override-model", temperature=0.2)
        self.assertEqual(completion, Completion("echo:hi there|override-model", prompt_tokens=11, completion_tokens=3))

    def test_http_error_raises_provider_error(self):
        with self.assertRaises(ProviderError) as ctx:
            self.provider("fail").complete("hi")
        self.assertIn("HTTP 500", str(ctx.exception))

    def test_unexpected_response_shape(self):
        with self.assertRaises(ProviderError) as ctx:
            self.provider("weird").complete("hi")
        self.assertIn("unexpected response", str(ctx.exception))

    def test_unreachable_endpoint(self):
        provider = OpenAICompatibleProvider("m", base_url="http://127.0.0.1:1/v1", api_key="k", timeout=2)
        with self.assertRaises(ProviderError) as ctx:
            provider.complete("hi")
        self.assertIn("failed", str(ctx.exception))

    def test_missing_api_key(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            with self.assertRaises(ProviderError) as ctx:
                OpenAICompatibleProvider("m")
        self.assertIn("OPENAI_API_KEY", str(ctx.exception))

    def test_env_configuration_and_trailing_slash(self):
        env = {"OPENAI_API_KEY": "from-env", "OPENAI_BASE_URL": f"http://127.0.0.1:{self.port}/v1/"}
        with mock.patch.dict(os.environ, env, clear=False):
            provider = OpenAICompatibleProvider("m")
        self.assertEqual(provider.api_key, "from-env")
        self.assertEqual(provider.base_url, f"http://127.0.0.1:{self.port}/v1")
        self.assertEqual(provider.complete("x").text, "echo:x|m")


class BuildProviderTest(unittest.TestCase):
    def test_mock(self):
        provider = build_provider("mock", suite_default_response="d")
        self.assertIsInstance(provider, MockProvider)
        self.assertEqual(provider.default_response, "d")

    def test_openai_uses_model_default(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "k"}, clear=False):
            provider = build_provider("openai")
            named = build_provider("openai", model="gpt-x")
        self.assertEqual(provider.model, "gpt-4o-mini")
        self.assertEqual(named.model, "gpt-x")

    def test_unknown_provider(self):
        with self.assertRaises(ProviderError):
            build_provider("nope")


def write_suite(directory: Path, suite: dict, prompt: str = "Say hi to {{ name }}.") -> Path:
    (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    path = directory / "cases.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    return path


class LoadSuiteTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    BASE = {"name": "demo", "prompt": "prompt.txt", "cases": [{"id": "a", "vars": {"name": "Ada"}, "assert": [{"type": "contains", "value": "Ada"}]}]}

    def test_valid_suite(self):
        suite = load_suite(write_suite(self.dir, self.BASE))
        self.assertEqual(suite.name, "demo")
        self.assertEqual(suite.prompt_template, "Say hi to {{ name }}.")
        self.assertEqual(suite.provider, "mock")
        self.assertEqual(suite.temperature, 0.0)
        self.assertEqual([c["id"] for c in suite.cases], ["a"])
        self.assertEqual(suite.cases[0]["vars"], {"name": "Ada"})
        self.assertEqual(len(suite.cases[0]["assert"]), 1)

    def test_defaults_and_optional_fields(self):
        data = {"prompt": "prompt.txt", "cases": [{"id": "a"}], "model": "m", "temperature": 0.3, "provider": "openai", "mock_response": "x", "pricing": {"input_per_mtok": 1, "output_per_mtok": 2}}
        suite = load_suite(write_suite(self.dir, data))
        self.assertEqual(suite.name, "cases")  # falls back to the file stem
        self.assertEqual(suite.model, "m")
        self.assertEqual(suite.temperature, 0.3)
        self.assertEqual(suite.provider, "openai")
        self.assertEqual(suite.mock_response, "x")
        self.assertEqual(suite.pricing["output_per_mtok"], 2)
        self.assertEqual(suite.cases[0]["vars"], {})
        self.assertEqual(suite.cases[0]["assert"], [])

    def test_errors(self):
        cases = [
            ("missing file", None, "suite file not found"),
            ("missing prompt field", {"cases": [{"id": "a"}]}, "missing the 'prompt' field"),
            ("missing prompt file", {"prompt": "nope.txt", "cases": [{"id": "a"}]}, "prompt template not found"),
            ("no cases", {"prompt": "prompt.txt", "cases": []}, "non-empty 'cases'"),
            ("case without id", {"prompt": "prompt.txt", "cases": [{"vars": {}}]}, "missing an 'id'"),
            ("duplicate ids", {"prompt": "prompt.txt", "cases": [{"id": "a"}, {"id": "a"}]}, "duplicate case id"),
            ("vars not an object", {"prompt": "prompt.txt", "cases": [{"id": "a", "vars": [1]}]}, "'vars' must be an object"),
            ("assert not a list", {"prompt": "prompt.txt", "cases": [{"id": "a", "assert": {"type": "contains"}}]}, "'assert' must be a list"),
        ]
        for label, data, fragment in cases:
            with self.subTest(label):
                path = self.dir / ("bad.json" if data is None else "cases.json")
                (self.dir / "prompt.txt").write_text("hi", encoding="utf-8")
                if data is not None:
                    path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(SuiteError) as ctx:
                    load_suite(path)
                self.assertIn(fragment, str(ctx.exception))
                if path.exists():
                    path.unlink()

    def test_invalid_json_and_non_object(self):
        bad = self.dir / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        with self.assertRaises(SuiteError) as ctx:
            load_suite(bad)
        self.assertIn("not valid JSON", str(ctx.exception))
        bad.write_text("[1, 2]", encoding="utf-8")
        with self.assertRaises(SuiteError) as ctx:
            load_suite(bad)
        self.assertIn("must be a JSON object", str(ctx.exception))


class RunSuiteTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def suite(self, cases, **extra):
        data = {"name": "greetings", "prompt": "prompt.txt", "cases": cases}
        data.update(extra)
        return load_suite(write_suite(self.dir, data))

    def test_results_summary_and_costs(self):
        suite = self.suite(
            [
                {"id": "passing", "vars": {"name": "Ada"}, "mock_output": "hello world", "assert": [{"type": "contains", "value": "hello"}]},
                {"id": "failing", "vars": {"name": "Bob"}, "mock_output": "bye", "assert": [{"type": "contains", "value": "hello"}]},
                {"id": "defaulted", "vars": {"name": "Cy"}, "assert": [{"type": "contains", "value": "default"}]},
            ],
            pricing={"input_per_mtok": 2.0, "output_per_mtok": 4.0},
            mock_response="default ok",
        )
        run = run_suite(suite, MockProvider(suite.mock_response))
        self.assertEqual((run.suite_name, run.provider, run.model), ("greetings", "mock", None))
        self.assertEqual((run.total, run.passed_count, run.failed_count), (3, 2, 1))
        self.assertAlmostEqual(run.pass_rate, 2 / 3)

        passing, failing, defaulted = run.results
        self.assertTrue(passing.passed)
        self.assertEqual(passing.output, "hello world")
        self.assertEqual(passing.prompt_chars, len("Say hi to Ada."))
        self.assertEqual(passing.est_prompt_tokens, estimate_tokens("Say hi to Ada."))
        self.assertEqual(passing.est_completion_tokens, estimate_tokens("hello world"))
        self.assertEqual(passing.cost_usd, passing.est_prompt_tokens / 1e6 * 2.0 + passing.est_completion_tokens / 1e6 * 4.0)
        self.assertIsNone(passing.prompt_tokens)
        self.assertGreaterEqual(passing.latency_ms, 0.0)

        self.assertFalse(failing.passed)
        self.assertEqual(failing.assertions[0].detail, "expected output to contain 'hello'")
        self.assertEqual(defaulted.output, "default ok")
        self.assertTrue(defaulted.passed)
        self.assertAlmostEqual(run.total_cost_usd, sum(r.cost_usd for r in run.results))

    def test_without_pricing_cost_is_none(self):
        suite = self.suite([{"id": "a", "vars": {"name": "Ada"}, "mock_output": "ok"}])
        run = run_suite(suite, MockProvider())
        self.assertIsNone(run.results[0].cost_usd)
        self.assertIsNone(run.total_cost_usd)

    def test_missing_variable_fails_case_without_aborting(self):
        suite = self.suite(
            [
                {"id": "broken", "vars": {}, "mock_output": "unused"},
                {"id": "fine", "vars": {"name": "Ada"}, "mock_output": "Ada", "assert": [{"type": "contains", "value": "Ada"}]},
            ]
        )
        run = run_suite(suite, MockProvider())
        self.assertEqual(run.total, 2)
        self.assertFalse(run.results[0].passed)
        self.assertEqual(run.results[0].error, "missing variable: name")
        self.assertEqual(run.results[0].output, "")
        self.assertTrue(run.results[1].passed)

    def test_provider_error_fails_case_without_aborting(self):
        class FlakyProvider:
            name = "flaky"

            def __init__(self):
                self.calls = 0

            def complete(self, prompt, *, case=None, model=None, temperature=0.0):
                self.calls += 1
                if self.calls == 1:
                    raise ProviderError("boom")
                return Completion("Ada is here")

        suite = self.suite(
            [
                {"id": "first", "vars": {"name": "Ada"}, "assert": [{"type": "contains", "value": "Ada"}]},
                {"id": "second", "vars": {"name": "Ada"}, "assert": [{"type": "contains", "value": "Ada"}]},
            ]
        )
        run = run_suite(suite, FlakyProvider())
        self.assertEqual(run.results[0].error, "boom")
        self.assertFalse(run.results[0].passed)
        self.assertTrue(run.results[0].est_prompt_tokens > 0)
        self.assertTrue(run.results[1].passed)
        self.assertEqual(run.provider, "flaky")

    def test_model_and_temperature_are_forwarded(self):
        class RecordingProvider:
            name = "recording"

            def __init__(self):
                self.calls = []

            def complete(self, prompt, *, case=None, model=None, temperature=0.0):
                self.calls.append((prompt, model, temperature))
                return Completion("ok")

        suite = self.suite([{"id": "a", "vars": {"name": "Ada"}}], model="suite-model", temperature=0.1)
        recorder = RecordingProvider()
        run = run_suite(suite, recorder, model="override-model", temperature=0.7)
        self.assertEqual(recorder.calls, [("Say hi to Ada.", "override-model", 0.7)])
        self.assertEqual(run.model, "override-model")

        recorder.calls.clear()
        run_suite(suite, recorder)
        self.assertEqual(recorder.calls, [("Say hi to Ada.", "suite-model", 0.1)])

    def test_fallback_mock_output_is_deterministic(self):
        suite = self.suite([{"id": "a", "vars": {"name": "Ada"}}])
        run = run_suite(suite, MockProvider())
        self.assertTrue(run.results[0].output.startswith("[mock:"))
        self.assertTrue(run.results[0].passed)


if __name__ == "__main__":
    unittest.main()

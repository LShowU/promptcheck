from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from promptcheck.cache import ResponseCache
from promptcheck.providers import Completion, ProviderError, is_retryable
from promptcheck.runner import load_suite, run_suite


def write_suite(directory: Path, cases: list[dict], **extra) -> Path:
    prompt = extra.pop("prompt_text", "Say hi to {{ name }}.")
    (directory / "prompt.txt").write_text(prompt, encoding="utf-8")
    suite = {"name": "demo", "prompt": "prompt.txt", "cases": cases}
    suite.update(extra)
    path = directory / "cases.json"
    path.write_text(json.dumps(suite), encoding="utf-8")
    return path


class SlowProvider:
    """Records the concurrency reached and sleeps so overlap is observable."""

    name = "slow"

    def __init__(self, delay: float = 0.15) -> None:
        self.delay = delay
        self.calls = 0
        self._lock = __import__("threading").Lock()
        self.active = 0
        self.peak = 0

    def complete(self, prompt, *, case=None, model=None, temperature=0.0):
        with self._lock:
            self.calls += 1
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return Completion(f"answer for {case['id']}")


class FlakyProvider:
    name = "flaky"

    def __init__(self, failures: int, error: ProviderError | None = None) -> None:
        self.failures = failures
        self.error = error or ProviderError("rate limited", status_code=429)
        self.calls = 0

    def complete(self, prompt, *, case=None, model=None, temperature=0.0):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return Completion("recovered")


class ConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def cases(self, n: int = 4) -> list[dict]:
        return [
            {"id": f"c{i}", "vars": {"name": f"n{i}"}, "assert": [{"type": "contains", "value": f"c{i}"}]}
            for i in range(n)
        ]

    def test_jobs_run_concurrently(self):
        suite = load_suite(write_suite(self.dir, self.cases(4)))
        provider = SlowProvider()
        started = time.monotonic()
        run = run_suite(suite, provider, jobs=4)
        elapsed = time.monotonic() - started
        self.assertEqual(provider.calls, 4)
        self.assertGreater(provider.peak, 1, "cases did not overlap")
        self.assertLess(elapsed, 4 * 0.15, "run was serialized")
        self.assertEqual([r.id for r in run.results], ["c0", "c1", "c2", "c3"])
        self.assertTrue(all(r.passed for r in run.results))

    def test_sequential_by_default(self):
        suite = load_suite(write_suite(self.dir, self.cases(3)))
        provider = SlowProvider(delay=0.02)
        run = run_suite(suite, provider)
        self.assertEqual(provider.peak, 1)
        self.assertEqual([r.id for r in run.results], ["c0", "c1", "c2"])

    def test_one_failing_worker_does_not_lose_the_others(self):
        class Exploding:
            name = "boom"

            def complete(self, prompt, *, case=None, model=None, temperature=0.0):
                if case["id"] == "c1":
                    raise RuntimeError("boom")
                return Completion(f"answer for {case['id']}")

        suite = load_suite(write_suite(self.dir, self.cases(3)))
        run = run_suite(suite, Exploding(), jobs=3)
        self.assertEqual([r.passed for r in run.results], [True, False, True])
        self.assertIn("boom", run.results[1].error or "")

    def test_invalid_jobs(self):
        suite = load_suite(write_suite(self.dir, self.cases(1)))
        with self.assertRaises(ValueError):
            run_suite(suite, SlowProvider(delay=0), jobs=0)


class RetryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def suite(self):
        return load_suite(
            write_suite(
                self.dir,
                [{"id": "a", "vars": {"name": "Ada"}, "assert": [{"type": "contains", "value": "recovered"}]}],
            )
        )

    def test_transient_error_is_retried(self):
        provider = FlakyProvider(failures=1)
        sleeps: list[float] = []
        run = run_suite(self.suite(), provider, retries=3, sleep=sleeps.append)
        result = run.results[0]
        self.assertTrue(result.passed)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.retries, 1)
        self.assertEqual(provider.calls, 2)
        self.assertEqual(len(sleeps), 1)
        self.assertGreater(sleeps[0], 0)

    def test_backoff_grows_and_is_capped(self):
        provider = FlakyProvider(failures=3)
        sleeps: list[float] = []
        run = run_suite(self.suite(), provider, retries=3, backoff=0.5, max_backoff=1.0, sleep=sleeps.append)
        self.assertEqual(len(sleeps), 3)
        self.assertLessEqual(sleeps[0], 0.5)
        self.assertLessEqual(sleeps[1], 1.0)
        self.assertLessEqual(sleeps[2], 1.0)
        self.assertTrue(run.results[0].passed)

    def test_non_retryable_error_is_not_retried(self):
        provider = FlakyProvider(failures=1, error=ProviderError("bad request", status_code=400))
        sleeps: list[float] = []
        run = run_suite(self.suite(), provider, retries=3, sleep=sleeps.append)
        self.assertFalse(run.results[0].passed)
        self.assertEqual(run.results[0].attempts, 1)
        self.assertEqual(provider.calls, 1)
        self.assertEqual(sleeps, [])

    def test_retry_budget_exhausted(self):
        provider = FlakyProvider(failures=99)
        sleeps: list[float] = []
        run = run_suite(self.suite(), provider, retries=2, sleep=sleeps.append)
        self.assertFalse(run.results[0].passed)
        self.assertEqual(run.results[0].attempts, 3)
        self.assertEqual(provider.calls, 3)
        self.assertEqual(len(sleeps), 2)
        self.assertIn("rate limited", run.results[0].error or "")

    def test_is_retryable_matrix(self):
        self.assertTrue(is_retryable(ProviderError("429", status_code=429)))
        self.assertTrue(is_retryable(ProviderError("500", status_code=500)))
        self.assertFalse(is_retryable(ProviderError("401", status_code=401)))
        self.assertFalse(is_retryable(ProviderError("plain")))
        self.assertFalse(is_retryable(RuntimeError("x")))


class CacheTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def suite(self, assert_value: str = "answer"):
        return load_suite(
            write_suite(
                self.dir,
                [
                    {"id": "a", "vars": {"name": "Ada"}, "assert": [{"type": "contains", "value": assert_value}]},
                    {"id": "b", "vars": {"name": "Bob"}, "assert": [{"type": "contains", "value": assert_value}]},
                ],
            )
        )

    def test_second_run_hits_cache_and_skips_provider(self):
        path = self.dir / "cache.json"
        provider = SlowProvider(delay=0.0)
        first = run_suite(self.suite(), provider, cache=ResponseCache(path))
        self.assertEqual(provider.calls, 2)
        self.assertEqual(first.cached_count, 0)

        second = run_suite(self.suite(), provider, cache=ResponseCache(path))
        self.assertEqual(provider.calls, 2, "provider was called despite the cache")
        self.assertEqual(second.cached_count, 2)
        self.assertTrue(all(r.cached for r in second.results))
        self.assertEqual([r.output for r in second.results], [r.output for r in first.results])

    def test_cache_is_keyed_by_model_and_temperature(self):
        path = self.dir / "cache.json"
        provider = SlowProvider(delay=0.0)
        run_suite(self.suite(), provider, cache=ResponseCache(path))
        self.assertEqual(provider.calls, 2)

        run_suite(self.suite(), provider, model="other-model", cache=ResponseCache(path))
        self.assertEqual(provider.calls, 4)

        run_suite(self.suite(), provider, temperature=0.9, cache=ResponseCache(path))
        self.assertEqual(provider.calls, 6)

    def test_cache_never_hides_a_failing_assertion(self):
        path = self.dir / "cache.json"
        provider = SlowProvider(delay=0.0)
        run_suite(self.suite("answer"), provider, cache=ResponseCache(path))
        self.assertEqual(provider.calls, 2)

        # Same prompt, different assertion: the cached output must still be re-checked.
        run = run_suite(self.suite("impossible"), provider, cache=ResponseCache(path))
        self.assertEqual(provider.calls, 2)
        self.assertEqual(run.cached_count, 2)
        self.assertFalse(any(r.passed for r in run.results))

    def test_disabled_cache_never_reads_or_writes(self):
        path = self.dir / "cache.json"
        provider = SlowProvider(delay=0.0)
        cache = ResponseCache(path, enabled=False)
        run_suite(self.suite(), provider, cache=cache)
        run_suite(self.suite(), provider, cache=cache)
        self.assertEqual(provider.calls, 4)
        self.assertFalse(path.exists())

    def test_corrupt_cache_file_is_ignored(self):
        path = self.dir / "cache.json"
        path.write_text("{ not json", encoding="utf-8")
        provider = SlowProvider(delay=0.0)
        run = run_suite(self.suite(), provider, cache=ResponseCache(path))
        self.assertEqual(provider.calls, 2)
        self.assertTrue(all(r.passed for r in run.results))


if __name__ == "__main__":
    unittest.main()

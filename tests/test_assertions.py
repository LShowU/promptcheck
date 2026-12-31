import unittest

from promptcheck.assertions import SUPPORTED_TYPES, AssertionResult, evaluate, evaluate_all


class AssertionTestCase(unittest.TestCase):
    def assertPass(self, spec: dict, output: str) -> None:
        result = evaluate(spec, output)
        self.assertIsInstance(result, AssertionResult)
        self.assertTrue(result.ok, f"expected pass, got: {result.detail}")
        self.assertEqual(result.detail, "")

    def assertFail(self, spec: dict, output: str, fragment: str | None = None) -> None:
        result = evaluate(spec, output)
        self.assertFalse(result.ok)
        self.assertTrue(result.detail, "failures must carry an explanation")
        if fragment:
            self.assertIn(fragment, result.detail)


class StringAssertionsTest(AssertionTestCase):
    def test_contains(self):
        self.assertPass({"type": "contains", "value": "refund"}, "You can get a refund within 14 days.")
        self.assertFail({"type": "contains", "value": "refund"}, "No.", "expected output to contain 'refund'")

    def test_not_contains(self):
        self.assertPass({"type": "not_contains", "value": "sorry"}, "Happy to help.")
        self.assertFail({"type": "not_contains", "value": "sorry"}, "sorry, no", "not to contain 'sorry'")

    def test_regex(self):
        self.assertPass({"type": "regex", "value": r"within \d+ days"}, "refund within 14 days")
        self.assertFail({"type": "regex", "value": r"within \d+ days"}, "no window", "to match")

    def test_regex_is_multiline(self):
        self.assertPass({"type": "regex", "value": "^ERROR"}, "ok\nERROR boom")

    def test_invalid_regex_fails_gracefully(self):
        self.assertFail({"type": "regex", "value": "("}, "anything", "invalid assertion")

    def test_not_regex(self):
        self.assertPass({"type": "not_regex", "value": "cannot help"}, "sure, here is how")
        self.assertFail({"type": "not_regex", "value": "cannot help"}, "I cannot help with that", "not to match")

    def test_equals_ignores_surrounding_whitespace(self):
        self.assertPass({"type": "equals", "value": "hello"}, "  hello\n")
        self.assertFail({"type": "equals", "value": "hello"}, "hello!", "expected 'hello'")

    def test_starts_and_ends_with(self):
        self.assertPass({"type": "starts_with", "value": "{"}, '{"a": 1}')
        self.assertFail({"type": "starts_with", "value": "{"}, "[1]", "to start with")
        self.assertPass({"type": "ends_with", "value": "}"}, '{"a": 1}')
        self.assertFail({"type": "ends_with", "value": "}"}, "[1]", "to end with")

    def test_length_limits(self):
        self.assertPass({"type": "max_chars", "value": 5}, "abcde")
        self.assertFail({"type": "max_chars", "value": 4}, "abcde", "5 characters, limit is 4")
        self.assertPass({"type": "min_chars", "value": 3}, "abc")
        self.assertFail({"type": "min_chars", "value": 4}, "abc", "minimum is 4")


class JsonAssertionsTest(AssertionTestCase):
    SCHEMA = {
        "type": "object",
        "required": ["intent", "reply"],
        "properties": {"intent": {"type": "string"}, "reply": {"type": "string"}},
    }

    def test_json_valid(self):
        self.assertPass({"type": "json_valid"}, '{"a": 1}')
        self.assertPass({"type": "json_valid"}, "  [1, 2, 3]\n")
        self.assertFail({"type": "json_valid"}, "not json", "not valid JSON")

    def test_json_valid_with_schema(self):
        self.assertPass({"type": "json_valid", "schema": self.SCHEMA}, '{"intent": "refund", "reply": "ok"}')
        self.assertFail({"type": "json_valid", "schema": self.SCHEMA}, '{"intent": "refund"}', "missing required property 'reply'")

    def test_json_schema_requires_schema(self):
        self.assertFail({"type": "json_schema"}, '{"a": 1}', "invalid assertion")
        self.assertPass({"type": "json_schema", "schema": self.SCHEMA}, '{"intent": "a", "reply": "b"}')
        self.assertFail({"type": "json_schema", "schema": self.SCHEMA}, "nope", "not valid JSON")

    def test_error_list_is_truncated(self):
        schema = {"type": "object", "required": ["a", "b", "c", "d", "e"]}
        result = evaluate({"type": "json_valid", "schema": schema}, "{}")
        self.assertFalse(result.ok)
        self.assertIn("+2 more", result.detail)


class MalformedAssertionTest(unittest.TestCase):
    def test_unknown_type(self):
        result = evaluate({"type": "sounds_like"}, "x")
        self.assertFalse(result.ok)
        self.assertIn("unknown assertion type", result.detail)

    def test_missing_type(self):
        result = evaluate({"value": "x"}, "x")
        self.assertFalse(result.ok)
        self.assertIn("unknown assertion type", result.detail)

    def test_missing_value_is_invalid(self):
        result = evaluate({"type": "contains"}, "x")
        self.assertFalse(result.ok)
        self.assertIn("invalid assertion", result.detail)

    def test_wrong_value_type_is_invalid(self):
        result = evaluate({"type": "contains", "value": 5}, "5")
        self.assertFalse(result.ok)
        self.assertIn("invalid assertion", result.detail)

    def test_non_dict_assertion(self):
        result = evaluate("contains x", "x")
        self.assertFalse(result.ok)
        self.assertIn("must be an object", result.detail)

    def test_evaluate_all_runs_everything(self):
        results = evaluate_all(
            [{"type": "contains", "value": "a"}, {"type": "contains", "value": "z"}],
            "abc",
        )
        self.assertEqual([r.ok for r in results], [True, False])
        self.assertEqual(evaluate_all(None, "abc"), [])
        self.assertEqual(evaluate_all([], "abc"), [])

    def test_supported_types_sorted(self):
        self.assertIn("contains", SUPPORTED_TYPES)
        self.assertIn("json_schema", SUPPORTED_TYPES)
        self.assertEqual(list(SUPPORTED_TYPES), sorted(SUPPORTED_TYPES))


if __name__ == "__main__":
    unittest.main()

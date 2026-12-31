import unittest

from promptcheck.jsonschema_lite import validate

OBJECT_SCHEMA = {
    "type": "object",
    "required": ["name", "age"],
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer", "minimum": 0},
    },
    "additionalProperties": False,
}


class ValidateTest(unittest.TestCase):
    def test_valid_object(self):
        self.assertEqual(validate({"name": "Ada", "age": 36}, OBJECT_SCHEMA), [])

    def test_missing_required(self):
        self.assertEqual(
            validate({"name": "Ada"}, OBJECT_SCHEMA),
            ["$: missing required property 'age'"],
        )

    def test_wrong_type(self):
        errors = validate("x", {"type": "integer"})
        self.assertEqual(len(errors), 1)
        self.assertIn("expected type integer, got str", errors[0])

    def test_booleans_are_not_numbers(self):
        self.assertTrue(validate(True, {"type": "integer"}))
        self.assertTrue(validate(True, {"type": "number"}))
        self.assertEqual(validate(3, {"type": "number"}), [])
        self.assertEqual(validate(3.5, {"type": "number"}), [])
        self.assertTrue(validate(3.5, {"type": "integer"}))

    def test_type_list(self):
        schema = {"type": ["string", "null"]}
        self.assertEqual(validate(None, schema), [])
        self.assertEqual(validate("a", schema), [])
        self.assertTrue(validate(1, schema))

    def test_enum_and_const(self):
        self.assertEqual(validate("refund", {"enum": ["refund", "reship"]}), [])
        self.assertIn("is not one of", validate("other", {"enum": ["refund", "reship"]})[0])
        self.assertEqual(validate("a", {"const": "a"}), [])
        self.assertIn("expected const", validate("b", {"const": "a"})[0])

    def test_string_and_number_bounds(self):
        self.assertTrue(validate("abc", {"minLength": 4}))
        self.assertTrue(validate("abc", {"maxLength": 2}))
        self.assertTrue(validate("abc", {"pattern": r"^\d+$"}))
        self.assertEqual(validate("123", {"pattern": r"^\d+$"}), [])
        self.assertTrue(validate(-1, {"minimum": 0}))
        self.assertTrue(validate(5, {"maximum": 4}))

    def test_nested_error_paths(self):
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id"],
                        "properties": {"id": {"type": "integer"}},
                    },
                }
            },
        }
        errors = validate({"items": [{"id": 1}, {"id": "two"}]}, schema)
        self.assertEqual(errors, ["$.items[1].id: expected type integer, got str"])

    def test_additional_properties_false(self):
        errors = validate({"name": "Ada", "age": 1, "extra": True}, OBJECT_SCHEMA)
        self.assertEqual(errors, ["$: unexpected property 'extra'"])

    def test_additional_properties_schema(self):
        schema = {
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "additionalProperties": {"type": "integer"},
        }
        self.assertEqual(validate({"a": 1, "b": 2}, schema), [])
        self.assertEqual(validate({"a": 1, "b": "x"}, schema), ["$.b: expected type integer, got str"])

    def test_array_bounds(self):
        self.assertTrue(validate([1], {"type": "array", "minItems": 2}))
        self.assertTrue(validate([1, 2, 3], {"type": "array", "maxItems": 2}))
        self.assertEqual(validate([1, 2], {"type": "array", "minItems": 1, "maxItems": 2}), [])

    def test_unknown_keywords_are_ignored(self):
        self.assertEqual(validate("anything", {"description": "free text", "x-custom": 1}), [])
        self.assertEqual(validate("anything", None), [])
        self.assertEqual(validate({"a": 1}, {"type": "object"}), [])

    def test_type_mismatch_stops_further_checks(self):
        errors = validate("abc", {"type": "object", "required": ["x"]})
        self.assertEqual(len(errors), 1)
        self.assertIn("expected type object", errors[0])


if __name__ == "__main__":
    unittest.main()

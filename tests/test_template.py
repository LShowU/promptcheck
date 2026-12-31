import unittest

from promptcheck.template import MissingVariable, find_variables, render


class TemplateTest(unittest.TestCase):
    def test_basic_substitution(self):
        self.assertEqual(render("Hello {{ name }}!", {"name": "Ada"}), "Hello Ada!")

    def test_spacing_variants(self):
        self.assertEqual(render("{{a}} + {{ b }}", {"a": 1, "b": 2}), "1 + 2")

    def test_value_stringification(self):
        template = "n={{n}} f={{f}} t={{t}} fa={{fa}} z={{z}} l={{l}} d={{d}}"
        values = {"n": 3, "f": 1.5, "t": True, "fa": False, "z": None, "l": [1, "a"], "d": {"k": 1}}
        self.assertEqual(
            render(template, values),
            'n=3 f=1.5 t=true fa=false z= l=[1, "a"] d={"k": 1}',
        )

    def test_dotted_lookup(self):
        self.assertEqual(
            render("{{ user.name }} is {{ user.age }}", {"user": {"name": "Ada", "age": 36}}),
            "Ada is 36",
        )

    def test_missing_variable_raises(self):
        with self.assertRaises(MissingVariable) as ctx:
            render("Hi {{ who }}", {})
        self.assertEqual(ctx.exception.name, "who")
        self.assertIsInstance(ctx.exception, KeyError)
        self.assertEqual(str(ctx.exception), "missing variable: who")

    def test_missing_nested_variable(self):
        with self.assertRaises(MissingVariable) as ctx:
            render("{{ user.email }}", {"user": {"name": "Ada"}})
        self.assertEqual(ctx.exception.name, "user.email")

    def test_non_placeholder_braces_are_untouched(self):
        text = 'JSON {"a": 1} and {{ not a placeholder }} and {{ 1 }}'
        self.assertEqual(render(text, {}), text)

    def test_plain_text_without_variables(self):
        self.assertEqual(render("plain text", None), "plain text")

    def test_braces_in_values_are_not_expanded_again(self):
        self.assertEqual(render("{{ a }}", {"a": "{{ b }}"}), "{{ b }}")

    def test_find_variables(self):
        self.assertEqual(find_variables("{{a}} {{ b }} {{a}} {{ c.d }}"), ["a", "b", "c.d"])
        self.assertEqual(find_variables("no vars"), [])


if __name__ == "__main__":
    unittest.main()

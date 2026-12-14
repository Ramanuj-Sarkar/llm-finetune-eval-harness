"""Parsing and metrics (eval/common.py, eval/metrics.py)."""

import json
import unittest

import _paths  # noqa: F401

from common import extract_source, parse_prediction, schema_ok
from metrics import (coerce_text, line_prf, norm_age, score_example, score_example_content,
                     split_lines, token_f1, ungrounded_fraction)
from prompts import build_instruction_prompt

GOLD = {
    "min_age": "18 years",
    "max_age": None,
    "sex": "ALL",
    "inclusion_criteria_text": "- Adults with asthma\n- Written informed consent",
    "exclusion_criteria_text": "- Current smoker",
}
SOURCE = "Adults with asthma. Written informed consent. Current smoker. Age 18 years."


class ParsePredictionTest(unittest.TestCase):
    def test_bare_object_is_strict(self):
        self.assertEqual(parse_prediction(' {"a": 1} \n'), ({"a": 1}, "strict"))

    def test_prose_and_code_fences_are_lenient(self):
        for raw in ('Here you go: {"a": 1}', '```json\n{"a": 1}\n```'):
            with self.subTest(raw=raw):
                self.assertEqual(parse_prediction(raw), ({"a": 1}, "lenient"))

    def test_braces_inside_strings_do_not_end_the_object(self):
        self.assertEqual(parse_prediction('x {"a": "}{"} y'), ({"a": "}{"}, "lenient"))

    def test_unusable_output_is_invalid(self):
        for raw in ("", None, "no json here", "[1, 2]", '{"sex": "ALL", "min_age":'):
            with self.subTest(raw=raw):
                self.assertEqual(parse_prediction(raw), (None, "invalid"))

    def test_bad_escape_is_only_fixed_with_repair(self):
        raw = r'{"a": "at least 5\%"}'
        self.assertEqual(parse_prediction(raw), (None, "invalid"))
        self.assertEqual(parse_prediction(raw, repair=True), ({"a": "at least 5\\%"}, "lenient"))

    def test_repair_leaves_valid_escapes_alone(self):
        obj, _ = parse_prediction(r'{"a": "x \\% y \% z"}', repair=True)
        self.assertEqual(obj, {"a": r"x \% y \% z"})


class SchemaTest(unittest.TestCase):
    def test_gold_shape_is_accepted(self):
        self.assertTrue(schema_ok(GOLD))

    def test_deviations_are_rejected(self):
        bad = {
            "extra key": {**GOLD, "note": "x"},
            "missing key": {k: v for k, v in GOLD.items() if k != "max_age"},
            "numeric age": {**GOLD, "min_age": 18},
            "unknown sex": {**GOLD, "sex": "female"},
            "list criteria": {**GOLD, "inclusion_criteria_text": ["a"]},
            "null criteria": {**GOLD, "exclusion_criteria_text": None},
            "not an object": [GOLD],
        }
        for name, obj in bad.items():
            with self.subTest(name):
                self.assertFalse(schema_ok(obj))


class TextMetricTest(unittest.TestCase):
    def test_token_f1(self):
        self.assertEqual(token_f1("", ""), 1.0)
        self.assertEqual(token_f1("a", ""), 0.0)
        self.assertEqual(token_f1("", "a"), 0.0)
        self.assertEqual(token_f1("Adults, WITH asthma!", "adults with asthma"), 1.0)
        self.assertAlmostEqual(token_f1("a b", "a c"), 0.5)

    def test_line_matching_is_one_to_one(self):
        precision, recall, f1 = line_prf("- current smoker\n- current smoker", "- current smoker")
        self.assertEqual((precision, recall), (0.5, 1.0))
        self.assertAlmostEqual(f1, 2 / 3)

    def test_line_matching_ignores_order_and_handles_empty_sides(self):
        self.assertEqual(line_prf("- b b\n- a a", "- a a\n- b b"), (1.0, 1.0, 1.0))
        self.assertEqual(line_prf("", ""), (1.0, 1.0, 1.0))
        self.assertEqual(line_prf("- a", ""), (0.0, 0.0, 0.0))
        self.assertEqual(line_prf("", "- a"), (0.0, 0.0, 0.0))

    def test_bullets_and_numbering_are_stripped(self):
        self.assertEqual(split_lines("- a\n* b\n\n1. c\n2) d\n- 1.5 mg/dL"),
                         ["a", "b", "c", "d", "1.5 mg/dL"])
        self.assertEqual(split_lines(["not", "text"]), [])

    def test_leading_decimal_is_not_numbering(self):
        self.assertEqual(split_lines("2.5 times ULN"), ["2.5 times ULN"])
        self.assertEqual(coerce_text(["2.5 times ULN"]), "- 2.5 times ULN")

    def test_ungrounded_fraction(self):
        source = "Adults with asthma."
        self.assertIsNone(ungrounded_fraction("", source))
        self.assertEqual(ungrounded_fraction("- adults with asthma\n- diabetic patients only", source), 0.5)


class ContentViewTest(unittest.TestCase):
    def test_age_normalisation(self):
        self.assertEqual(norm_age("18"), norm_age("18 Years"))
        for nullish in (None, "null", "None", "", "N/A"):
            with self.subTest(nullish=nullish):
                self.assertIsNone(norm_age(nullish))
        self.assertNotEqual(norm_age("6 months"), norm_age("6 years"))

    def test_lists_become_bulleted_lines(self):
        self.assertEqual(coerce_text(["- a", "b", " "]), "- a\n- b")
        self.assertEqual(coerce_text(None), "")


class ScoreExampleTest(unittest.TestCase):
    def test_perfect_output(self):
        row = score_example(json.dumps(GOLD), GOLD, SOURCE)
        self.assertEqual((row["json_strict"], row["schema_ok"], row["composite"]), (1.0, 1.0, 1.0))

    def test_unparseable_output_scores_zero(self):
        for score, key in ((score_example, "composite"), (score_example_content, "composite_content")):
            with self.subTest(key):
                self.assertEqual(score("sorry", GOLD, SOURCE)[key], 0.0)

    def test_list_output_fails_strict_but_passes_content(self):
        raw = json.dumps({
            "min_age": "18", "max_age": "null", "sex": "ALL",
            "inclusion_criteria_text": ["Adults with asthma", "Written informed consent"],
            "exclusion_criteria_text": ["Current smoker"],
        })
        strict = score_example(raw, GOLD, SOURCE)
        self.assertEqual((strict["schema_ok"], strict["inclusion_line_f1"]), (0.0, 0.0))
        self.assertEqual(score_example_content(raw, GOLD, SOURCE)["composite_content"], 1.0)


class PromptRoundTripTest(unittest.TestCase):
    def test_source_is_recovered_from_the_prompt(self):
        text = 'Inclusion Criteria:\n\n* "quoted" text\n"""\nstill inside'
        self.assertEqual(extract_source(build_instruction_prompt(text)), text)


if __name__ == "__main__":
    unittest.main()

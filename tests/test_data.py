"""Label cleaning and data splits (data/prepare_finetune_dataset.py)."""

import collections
import hashlib
import json
import string
import unittest

import _paths  # noqa: F401
import _dataset

import prompts
from prepare_finetune_dataset import canonical_age, canonicalize, unescape_markdown

# sha256 of the sorted test-set NCT IDs behind the reported results.
TEST_IDS_SHA256 = "ad18b28556e3a1a5c3fac0949ccc2b55f3a8239ebb1bf8956c238a23f39d3719"

# Known duplicates, disclosed under Limitations in the README. The tests pin
# them exactly, so any new leak fails.
REPEATED_IN_TEST = {"NCT00654563"}
IN_VALID_AND_TEST = {"NCT00236626", "NCT00935077", "NCT03543644", "NCT04748263", "NCT06217614"}
SAME_TEXT_IN_TRAIN_AND_TEST = {"NCT01157078"}


class CanonicalAgeTest(unittest.TestCase):
    def test_table(self):
        cases = [
            (None, (None, "null")),
            ("", (None, "null")),
            ("null", (None, "nullstring")),
            ("N/A", (None, "nullstring")),
            ("18 years", ("18 years", "same")),
            ("18", ("18 years", "reformatted")),
            ("15.0 years", ("15 years", "reformatted")),
            ("1 Year", ("1 year", "reformatted")),
            ("6 mos", ("6 months", "reformatted")),
            ("1.5 years", ("1.5 years", "same")),
            ("18 years (except in Korea)", ("18 years", "reformatted")),
            ("Adult", (None, "dropped")),
            ("17 years 11 months", (None, "dropped")),
            ("18 decades", (None, "dropped")),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(canonical_age(value), expected)

    def test_comparison_words_are_discarded(self):
        """Current behaviour: the bound's direction and strictness are not kept."""
        for value in ("> 20 years", "< 20 years", "at least 20 years", "up to 20 years"):
            with self.subTest(value=value):
                self.assertEqual(canonical_age(value)[0], "20 years")


class TextCleaningTest(unittest.TestCase):
    def test_canonicalize(self):
        self.assertEqual(canonicalize([" Adults. ", "", r"HbA1c \< 7\%"]), "- Adults\n- HbA1c < 7%")
        self.assertEqual(canonicalize([]), "")
        self.assertEqual(canonicalize(None), "")

    def test_both_unescape_copies_agree(self):
        samples = ["\\" + c for c in string.printable]
        samples += [r"a \\% b", r"\< 5\% \> \*bold\*", "trailing \\"]
        for text in samples:
            with self.subTest(text=text):
                self.assertEqual(unescape_markdown(text), prompts.unescape_markdown(text))


class SplitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder, cls.splits = _dataset.build()
        cls.ids = {name: {r["nct_id"] for r in rows} for name, rows in cls.splits.items()}

    def test_sizes(self):
        self.assertEqual({k: len(v) for k, v in self.splits.items()},
                         {"train": 2021, "valid": 182, "test": 183})

    def test_test_set_is_unchanged(self):
        digest = hashlib.sha256("\n".join(sorted(self.ids["test"])).encode()).hexdigest()
        self.assertEqual(digest, TEST_IDS_SHA256)

    def test_reconstructed_split_matches_the_script_output(self):
        for name in ("valid", "test"):
            with self.subTest(name):
                written = _dataset.read_jsonl(self.folder / "mlx_data" / f"{name}.jsonl")
                self.assertEqual([json.loads(r["messages"][1]["content"]) for r in written],
                                 [r["output"] for r in self.splits[name]])

    def test_no_trial_id_is_shared_with_train(self):
        self.assertEqual(self.ids["train"] & self.ids["test"], set())
        self.assertEqual(self.ids["train"] & self.ids["valid"], set())

    def test_only_known_repeats_within_test(self):
        counts = collections.Counter(r["nct_id"] for r in self.splits["test"])
        self.assertEqual({k for k, n in counts.items() if n > 1}, REPEATED_IN_TEST)

    def test_only_known_overlap_between_valid_and_test(self):
        self.assertEqual(self.ids["valid"] & self.ids["test"], IN_VALID_AND_TEST)

    def test_only_known_identical_text_between_train_and_test(self):
        train_text = {r["input"] for r in self.splits["train"]}
        self.assertEqual({r["nct_id"] for r in self.splits["test"] if r["input"] in train_text},
                         SAME_TEXT_IN_TRAIN_AND_TEST)


if __name__ == "__main__":
    unittest.main()

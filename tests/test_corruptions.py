import unittest
from collections import Counter

from dyck.corruptions import (
    CORRUPTION_PROPERTIES,
    closing_order_corruptions,
    generate_corruptions,
)
from dyck.language import validate


class ClosingOrderCorruptionTest(unittest.TestCase):
    def test_preserves_surface_statistics_and_breaks_grammar(self):
        source = ("(", "[", "]", ")")
        corruptions = closing_order_corruptions(source)
        self.assertTrue(corruptions)
        source_openings = tuple(token for token in source if token in "([")
        for corrupted in corruptions:
            self.assertEqual(len(source), len(corrupted))
            self.assertEqual(Counter(source), Counter(corrupted))
            self.assertEqual(
                source_openings, tuple(token for token in corrupted if token in "([")
            )
            self.assertFalse(validate(corrupted).is_valid)

    def test_single_bracket_type_has_no_cross_type_swap(self):
        self.assertEqual((), closing_order_corruptions(("(", "(", ")", ")")))

    def test_all_catalog_corruptions_are_invalid_and_meet_declared_controls(self):
        source = ("(", "[", "]", ")", "[", "]")
        source_counts = Counter(source)
        source_openings = tuple(token for token in source if token in "([")
        for corruption_type, properties in CORRUPTION_PROPERTIES.items():
            with self.subTest(corruption_type=corruption_type):
                candidates = generate_corruptions(source, corruption_type)
                self.assertTrue(candidates)
                for candidate in candidates:
                    self.assertFalse(validate(candidate).is_valid)
                    if properties["preserves_length"]:
                        self.assertEqual(len(source), len(candidate))
                    if properties["preserves_token_counts"]:
                        self.assertEqual(source_counts, Counter(candidate))
                    if properties["preserves_opening_subsequence"]:
                        self.assertEqual(
                            source_openings,
                            tuple(token for token in candidate if token in "(["),
                        )


if __name__ == "__main__":
    unittest.main()

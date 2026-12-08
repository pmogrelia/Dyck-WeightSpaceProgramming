import unittest
from collections import Counter

from dyck.corruptions import closing_order_corruptions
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


if __name__ == "__main__":
    unittest.main()

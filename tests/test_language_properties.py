import itertools
import unittest

from dyck.generation import enumerate_valid_sequences
from dyck.language import TOKENS, validate


def independent_reference(tokens):
    matches = {")": "(", "]": "["}
    stack = []
    for token in tokens:
        if token in "([":
            stack.append(token)
        elif not stack or stack.pop() != matches[token]:
            return False
    return not stack


class LanguagePropertyTest(unittest.TestCase):
    def test_exhaustive_short_sequences_match_independent_reference(self):
        for length in range(7):
            for tokens in itertools.product(TOKENS, repeat=length):
                with self.subTest(tokens=tokens):
                    self.assertEqual(independent_reference(tokens), validate(tokens).is_valid)

    def test_enumeration_is_complete_through_three_pairs(self):
        # Sum_{n=0..3} Catalan(n) * 2**n = 1 + 2 + 8 + 40.
        sequences = list(
            enumerate_valid_sequences(
                min_length=0, max_length=6, min_depth=0, max_depth=3
            )
        )
        self.assertEqual(51, len(sequences))
        self.assertEqual(len(sequences), len(set(sequences)))
        self.assertTrue(all(validate(sequence).is_valid for sequence in sequences))

    def test_enumeration_depth_filter(self):
        sequences = list(
            enumerate_valid_sequences(
                min_length=4, max_length=4, min_depth=2, max_depth=2
            )
        )
        self.assertEqual(4, len(sequences))
        self.assertTrue(all(validate(sequence).max_depth_reached == 2 for sequence in sequences))


if __name__ == "__main__":
    unittest.main()

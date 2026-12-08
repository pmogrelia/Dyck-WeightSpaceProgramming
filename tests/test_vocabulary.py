import unittest

from dyck import BOS, EOS, PAD, TOKEN_TO_ID, decode_ids, encode_tokens
from dyck.language import validate


class VocabularyTest(unittest.TestCase):
    def test_canonical_ids_are_stable(self):
        self.assertEqual(
            {PAD: 0, BOS: 1, EOS: 2, "(": 3, ")": 4, "[": 5, "]": 6},
            TOKEN_TO_ID,
        )

    def test_round_trip_with_framing_and_padding(self):
        encoded = encode_tokens(("(", ")"), add_bos=True, add_eos=True, pad_to=6)
        self.assertEqual((1, 3, 4, 2, 0, 0), encoded)
        self.assertEqual((BOS, "(", ")", EOS), decode_ids(encoded, strip_padding=True))

    def test_adapter_only_tokens_are_rejected_in_input(self):
        for token in (PAD, BOS):
            with self.subTest(token=token), self.assertRaises(ValueError):
                encode_tokens((token,))
            self.assertEqual("unknown_token", validate((token,)).error_type)

    def test_unknown_tokens_and_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            encode_tokens(("x",))
        with self.assertRaises(ValueError):
            decode_ids((99,))

    def test_padding_cannot_truncate(self):
        with self.assertRaises(ValueError):
            encode_tokens(("(", ")"), add_bos=True, add_eos=True, pad_to=3)


if __name__ == "__main__":
    unittest.main()

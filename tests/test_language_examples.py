import unittest
from dataclasses import FrozenInstanceError

from dyck.language import EOS, analyze_prefixes, legal_next_tokens, summarize, validate


class ValidationExamplesTest(unittest.TestCase):
    def test_valid_examples(self):
        for tokens in [(), ("(", ")"), ("[", "]"), ("(", "[", "]", ")"), ("[", "(", ")", "]"), ("(", ")", "[", "]")]:
            with self.subTest(tokens=tokens):
                self.assertTrue(validate(tokens).is_valid)

    def test_error_types(self):
        examples = {
            (")", "("): "unexpected_close",
            ("(", "[", ")", "]"): "mismatched_close",
            ("(", "("): "unclosed_open",
            ("(", EOS): "early_eos",
            (EOS, "("): "token_after_eos",
            ("?",): "unknown_token",
        }
        for tokens, expected in examples.items():
            with self.subTest(tokens=tokens):
                result = validate(tokens)
                self.assertFalse(result.is_valid)
                self.assertEqual(expected, result.error_type)

    def test_eos_policy(self):
        self.assertTrue(validate(("(", ")", EOS), require_eos=True).is_valid)
        self.assertEqual("missing_eos", validate(("(", ")"), require_eos=True).error_type)
        self.assertTrue(validate(("(", ")"), require_eos=False).is_valid)

    def test_depth_policy_is_separate(self):
        tokens = ("(", "[", "]", ")")
        self.assertTrue(validate(tokens).is_valid)
        bounded = validate(tokens, max_allowed_depth=1)
        self.assertFalse(bounded.is_valid)
        self.assertEqual("depth_exceeded", bounded.error_type)
        self.assertEqual(2, bounded.max_depth_reached)

    def test_prefix_legal_tokens(self):
        self.assertEqual(("(", "[", EOS), legal_next_tokens(()))
        self.assertEqual(("(", "[", ")"), legal_next_tokens(("(",)))
        self.assertEqual((")",), legal_next_tokens(("(",), max_allowed_depth=1))
        self.assertEqual((), legal_next_tokens((")",)))

    def test_prefix_states_include_empty_prefix(self):
        states = analyze_prefixes(("(", ")"))
        self.assertEqual(3, len(states))
        self.assertEqual([0, 1, 2], [state.prefix_length for state in states])
        self.assertTrue(states[-1].eos_legal)

    def test_invalid_prefix_never_recovers(self):
        states = analyze_prefixes((")", "(", ")"))
        self.assertTrue(states[0].is_extendable)
        self.assertTrue(all(not state.is_extendable for state in states[1:]))
        self.assertTrue(all(state.legal_next_tokens == () for state in states[1:]))

    def test_summary(self):
        summary = summarize(("(", "[", "]", ")"))
        self.assertEqual(4, summary.length)
        self.assertEqual(2, summary.max_depth_reached)
        self.assertEqual(0, summary.final_depth)
        self.assertEqual({"(": 1, "[": 1, ")": 1, "]": 1}, dict(summary.token_counts))

    def test_negative_depth_bound_is_rejected(self):
        with self.assertRaises(ValueError):
            validate((), max_allowed_depth=-1)

    def test_results_are_deterministic_and_immutable(self):
        first = validate(("(", ")"))
        second = validate(("(", ")"))
        self.assertEqual(first, second)
        with self.assertRaises(FrozenInstanceError):
            first.is_valid = False


if __name__ == "__main__":
    unittest.main()

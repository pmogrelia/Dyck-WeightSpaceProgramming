import unittest

from dyck.dataset_schema import ExampleRecord, SplitConfig
from dyck.splits import assign_split, audit_records


def record(example_id, pair_id, tokens, is_valid, split):
    return ExampleRecord(
        schema_version="1.0",
        example_id=example_id,
        pair_id=pair_id,
        source_valid_id=None,
        tokens=tokens,
        is_valid=is_valid,
        length=len(tokens),
        max_depth_reached=1,
        reference_depth=1,
        token_counts=(),
        corruption_type=None,
        corruption_properties=(),
        first_error_index=None,
        observed_error_type=None,
        prefix_targets=(),
        split=split,
        generation_config_id="cfg",
    )


class SplitTest(unittest.TestCase):
    def test_assignment_is_deterministic(self):
        config = SplitConfig()
        first = assign_split("pair-1", 2, 10, config)
        self.assertEqual(first, assign_split("pair-1", 2, 10, config))

    def test_generalization_partitions(self):
        config = SplitConfig()
        self.assertEqual("test_depth_generalization", assign_split("a", 5, 16, config))
        self.assertEqual("test_length_generalization", assign_split("b", 4, 18, config))
        self.assertEqual(
            "test_depth_and_length_generalization", assign_split("c", 5, 18, config)
        )

    def test_assignment_rejects_unconfigured_ranges(self):
        config = SplitConfig(
            train_max_depth=4,
            depth_ood_min=6,
            depth_ood_max=8,
            train_max_length=16,
            length_ood_min=20,
        )
        with self.assertRaises(ValueError):
            assign_split("depth-gap", 5, 16, config)
        with self.assertRaises(ValueError):
            assign_split("depth-high", 9, 16, config)
        with self.assertRaises(ValueError):
            assign_split("length-gap", 4, 18, config)

    def test_audit_passes_clean_records(self):
        rows = (
            record("v", "p", ("(", ")"), True, "base_train"),
            record("i", "p", (")", "("), False, "base_train"),
        )
        self.assertTrue(audit_records(rows)["passed"])

    def test_audit_detects_pair_leakage(self):
        rows = (
            record("v", "p", ("(", ")"), True, "base_train"),
            record("i", "p", (")", "("), False, "validation"),
        )
        audit = audit_records(rows)
        self.assertFalse(audit["passed"])
        self.assertEqual(["p"], audit["pair_split_leakage"])


if __name__ == "__main__":
    unittest.main()

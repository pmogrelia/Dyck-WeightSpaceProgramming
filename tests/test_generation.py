import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from dyck.dataset_schema import GenerationConfig, SplitConfig
from dyck.generation import generate_records
from dyck.io import read_records, write_dataset
from dyck.language import EOS, validate
from dyck.splits import audit_records


class DatasetGenerationTest(unittest.TestCase):
    def setUp(self):
        self.config = GenerationConfig(
            seed=167,
            valid_count=12,
            invalid_per_valid=1,
            min_length=4,
            max_length=12,
            min_depth=1,
            max_depth=6,
            split=SplitConfig(
                train_max_depth=3,
                train_max_length=8,
                depth_ood_min=4,
                depth_ood_max=6,
                length_ood_min=10,
            ),
        )

    def test_generation_is_deterministic_and_balanced(self):
        first, first_stats = generate_records(self.config)
        second, second_stats = generate_records(self.config)
        self.assertEqual(first, second)
        self.assertEqual(first_stats.to_dict(), second_stats.to_dict())
        self.assertEqual(24, len(first))
        self.assertEqual(
            Counter({True: self.config.valid_count, False: self.config.valid_count}),
            Counter(record.is_valid for record in first),
        )
        self.assertTrue(audit_records(first)["passed"])

    def test_changing_seed_changes_sampled_examples(self):
        first, _ = generate_records(self.config)
        alternate_config = GenerationConfig(
            seed=self.config.seed + 1,
            valid_count=self.config.valid_count,
            invalid_per_valid=self.config.invalid_per_valid,
            min_length=self.config.min_length,
            max_length=self.config.max_length,
            min_depth=self.config.min_depth,
            max_depth=self.config.max_depth,
            split=self.config.split,
        )
        second, _ = generate_records(alternate_config)
        self.assertNotEqual(
            {record.tokens for record in first}, {record.tokens for record in second}
        )

    def test_pair_invariants(self):
        records, _ = generate_records(self.config)
        pairs = {}
        for item in records:
            pairs.setdefault(item.pair_id, []).append(item)
        self.assertEqual(self.config.valid_count, len(pairs))

        for rows in pairs.values():
            valid = next(row for row in rows if row.is_valid)
            invalid = next(row for row in rows if not row.is_valid)
            self.assertTrue(validate(valid.tokens).is_valid)
            self.assertFalse(validate(invalid.tokens).is_valid)
            self.assertEqual(valid.split, invalid.split)
            self.assertEqual(valid.length, invalid.length)
            self.assertEqual(valid.reference_depth, invalid.reference_depth)
            self.assertEqual(dict(valid.token_counts), dict(invalid.token_counts))
            self.assertEqual(valid.example_id, invalid.source_valid_id)
            self.assertEqual("closing_order", invalid.corruption_type)

    def test_prefix_targets_cover_empty_and_full_prefix(self):
        records, _ = generate_records(self.config)
        for item in records:
            self.assertEqual(item.length + 1, len(item.prefix_targets))
            self.assertEqual(0, item.prefix_targets[0]["prefix_length"])
            self.assertEqual(item.length, item.prefix_targets[-1]["prefix_length"])

    def test_eos_serialization(self):
        config = GenerationConfig(
            seed=2,
            valid_count=2,
            invalid_per_valid=1,
            min_length=4,
            max_length=8,
            min_depth=1,
            max_depth=4,
            include_eos=True,
        )
        records, _ = generate_records(config)
        self.assertTrue(all(record.tokens[-1] == EOS for record in records))
        self.assertTrue(all(record.length == len(record.tokens) - 1 for record in records))

    def test_write_and_read_round_trip(self):
        records, stats = generate_records(self.config)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            manifest = write_dataset(output, self.config, records, stats)
            self.assertEqual(len(records), manifest["record_count"])
            self.assertEqual(records, read_records(output / "records.jsonl"))
            for name in ["records.jsonl", "config.json", "quality_report.json", "manifest.json"]:
                self.assertTrue((output / name).is_file())
            report = json.loads((output / "quality_report.json").read_text())
            self.assertTrue(report["integrity_audit"]["passed"])
            self.assertIn("total_tokens", report["bracket_composition"])
            self.assertIn("records_by_composition", report["bracket_composition"])

    def test_serialized_outputs_are_reproducible_except_timestamp(self):
        records, stats = generate_records(self.config)
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            first_path = Path(first_dir)
            second_path = Path(second_dir)
            first_manifest = write_dataset(first_path, self.config, records, stats)
            second_manifest = write_dataset(second_path, self.config, records, stats)
            for name in ["records.jsonl", "config.json", "quality_report.json"]:
                self.assertEqual(
                    (first_path / name).read_bytes(), (second_path / name).read_bytes()
                )
            self.assertEqual(first_manifest["statistics"], second_manifest["statistics"])
            self.assertEqual(first_manifest["files"], second_manifest["files"])

    def test_invalid_configuration_fails_early(self):
        with self.assertRaises(ValueError):
            GenerationConfig(min_length=3).validate()
        with self.assertRaises(ValueError):
            GenerationConfig(
                min_depth=1,
                max_depth=5,
                split=SplitConfig(
                    train_max_depth=3,
                    depth_ood_min=5,
                    depth_ood_max=8,
                ),
            ).validate()


if __name__ == "__main__":
    unittest.main()

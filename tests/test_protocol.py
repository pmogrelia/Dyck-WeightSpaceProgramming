import json
import tempfile
import unittest
from pathlib import Path

from dyck.protocol import RunRecord, assert_split_access, write_run_record


class DataVisibilityTest(unittest.TestCase):
    def test_allowed_access(self):
        allowed = {
            "initial_training": "base_train",
            "fine_tuning": "adaptation",
            "weight_editing": "adaptation",
            "model_selection": "validation",
            "final_evaluation": "test_depth_generalization",
        }
        for stage, split in allowed.items():
            with self.subTest(stage=stage, split=split):
                assert_split_access(stage, split)

    def test_held_out_access_is_rejected_during_adaptation(self):
        for stage in ("initial_training", "fine_tuning", "weight_editing"):
            with self.subTest(stage=stage), self.assertRaises(PermissionError):
                assert_split_access(stage, "test_in_distribution")


class RunRecordTest(unittest.TestCase):
    def base_record(self, **changes):
        values = {
            "run_id": "run-001",
            "timestamp_utc": "2026-12-07T12:00:00Z",
            "condition": "baseline",
            "stage": "initial_training",
            "seed": 167,
            "source_checkpoint_id": "checkpoint-start",
            "output_checkpoint_id": "checkpoint-baseline",
            "dataset_manifest_sha256": "a" * 64,
            "visible_splits": ("base_train",),
            "command": "python train.py",
            "configuration": {"epochs": 10},
        }
        values.update(changes)
        return RunRecord(**values)

    def test_round_trip_serialization(self):
        record = self.base_record()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            write_run_record(path, record)
            loaded = json.loads(path.read_text())
            self.assertEqual("run-001", loaded["run_id"])
            self.assertEqual(["base_train"], loaded["visible_splits"])

    def test_weight_edit_requires_provenance(self):
        record = self.base_record(
            condition="weight_edited",
            stage="weight_editing",
            visible_splits=("adaptation",),
        )
        with self.assertRaises(ValueError):
            record.validate()

    def test_invalid_checksum_is_rejected(self):
        with self.assertRaises(ValueError):
            self.base_record(dataset_manifest_sha256="short").validate()

    def test_run_record_rejects_stage_split_mismatch(self):
        with self.assertRaises(PermissionError):
            self.base_record(visible_splits=("test_in_distribution",)).validate()


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path

from dyck.acceptor import batch_examples, load_acceptor_examples


class AcceptorAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.path = Path(self.temporary.name) / "records.jsonl"
        records = [
            {
                "example_id": "valid-1",
                "pair_id": "pair-1",
                "tokens": ["(", ")"],
                "is_valid": True,
                "split": "base_train",
                "length": 2,
                "reference_depth": 1,
                "corruption_type": None,
            },
            {
                "example_id": "invalid-1",
                "pair_id": "pair-1",
                "tokens": ["(", "]"],
                "is_valid": False,
                "split": "base_train",
                "length": 2,
                "reference_depth": 1,
                "corruption_type": "mismatched_close",
            },
        ]
        with self.path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")

    def tearDown(self):
        self.temporary.cleanup()

    def test_loads_authorized_acceptor_examples(self):
        examples = load_acceptor_examples(
            self.path, split="base_train", stage="initial_training"
        )
        self.assertEqual([item.label for item in examples], [1, 0])
        self.assertEqual(examples[0].token_ids, (3, 4))
        self.assertEqual(examples[1].corruption_type, "mismatched_close")

    def test_rejects_unauthorized_split(self):
        with self.assertRaises(PermissionError):
            load_acceptor_examples(
                self.path, split="base_train", stage="weight_editing"
            )

    def test_batches_without_reordering(self):
        examples = load_acceptor_examples(
            self.path, split="base_train", stage="initial_training"
        )
        batches = list(batch_examples(examples, 1))
        self.assertEqual([batch[0].example_id for batch in batches], ["valid-1", "invalid-1"])


if __name__ == "__main__":
    unittest.main()

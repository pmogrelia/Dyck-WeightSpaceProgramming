import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch model extra is not installed")
class LSTMWeightEditingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, AcceptorExample, LSTMAcceptor, collate_acceptor_batch
        global paper_hidden_size, trainable_parameter_count
        global apply_sparse_edit, export_weight_snapshot, load_checkpoint
        global save_checkpoint, sha256_file
        import torch
        from dyck.acceptor import AcceptorExample
        from dyck.lstm_acceptor import (
            LSTMAcceptor,
            collate_acceptor_batch,
            paper_hidden_size,
            trainable_parameter_count,
        )
        from dyck.weight_editing import (
            apply_sparse_edit,
            export_weight_snapshot,
            load_checkpoint,
            save_checkpoint,
            sha256_file,
        )

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        torch.manual_seed(167)
        self.model = LSTMAcceptor()
        self.source = self.root / "source.pt"
        save_checkpoint(self.source, self.model, {"seed": 167})

    def tearDown(self):
        self.temporary.cleanup()

    def test_paper_size_rule_and_model_parameter_count(self):
        self.assertEqual(paper_hidden_size(2, 8), 16)
        self.assertEqual(trainable_parameter_count(self.model), 2163)

    def test_variable_length_forward(self):
        examples = [
            AcceptorExample("a", "p1", (3, 4), 1, "base_train", 2, 1, "valid"),
            AcceptorExample("b", "p2", (3, 5, 6, 4), 1, "base_train", 4, 2, "valid"),
        ]
        input_ids, lengths, labels = collate_acceptor_batch(examples)
        logits = self.model(input_ids, lengths)
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertEqual(tuple(labels.shape), (2,))

    def test_checkpoint_round_trip_preserves_outputs(self):
        inputs = torch.tensor([[3, 4, 0], [5, 6, 3]])
        lengths = torch.tensor([2, 3])
        expected = self.model(inputs, lengths)
        loaded, metadata = load_checkpoint(self.source)
        actual = loaded(inputs, lengths)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(metadata["seed"], 167)
        self.assertEqual(loaded.config.architecture, "lstm_acceptor_hewitt2020_v1")

    def test_export_and_apply_sparse_edit(self):
        snapshot_path = self.root / "weights.json"
        report = export_weight_snapshot(self.source, snapshot_path)
        with snapshot_path.open("r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        total = sum(len(tensor["values"]) for tensor in snapshot["tensors"].values())
        self.assertEqual(total, 2163)
        self.assertEqual(snapshot["architecture"], "lstm_acceptor_hewitt2020_v1")
        self.assertEqual(report["source_checkpoint_sha256"], sha256_file(self.source))

        old_bias = float(self.model.classifier.bias.detach()[0].item())
        edit_path = self.root / "edit.json"
        with edit_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "format_version": "sparse-weight-edit-v1",
                    "source_checkpoint_sha256": sha256_file(self.source),
                    "edits": [
                        {
                            "parameter": "classifier.bias",
                            "updates": [{"flat_index": 0, "new_value": old_bias + 0.25}],
                        }
                    ],
                },
                handle,
            )
        output = self.root / "edited.pt"
        edit_report = apply_sparse_edit(self.source, edit_path, output)
        edited, metadata = load_checkpoint(output)
        self.assertAlmostEqual(float(edited.classifier.bias[0].item()), old_bias + 0.25)
        self.assertEqual(edit_report["changed_parameter_count"], 1)
        self.assertEqual(metadata["parent_checkpoint_sha256"], sha256_file(self.source))


if __name__ == "__main__":
    unittest.main()

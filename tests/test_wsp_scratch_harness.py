import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch model extra is not installed")
class WSPScratchHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global LSTMAcceptor, StaticResponseClient
        global ScratchHarnessSettings, build_scratch_prompt, run_scratch_one_shot
        from dyck.lstm_acceptor import LSTMAcceptor
        from dyck.wsp_provider import StaticResponseClient
        from dyck.wsp_scratch_harness import (
            ScratchHarnessSettings,
            build_scratch_prompt,
            run_scratch_one_shot,
        )

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = Path("data/master/v1").resolve()

    def tearDown(self):
        self.temporary.cleanup()

    def dense_program(self):
        model = LSTMAcceptor()
        tensors = {}
        for name, tensor in model.state_dict().items():
            tensors[name] = {
                "shape": list(tensor.shape),
                "values": [0.0] * tensor.numel(),
            }
        tensors["classifier.bias"]["values"] = [-1.0]
        return {
            "format_version": "dense-weight-program-v1",
            "architecture": model.config.architecture,
            "rationale": "deterministic test program",
            "tensors": tensors,
        }

    def test_prompt_contains_contract_but_no_checkpoint_or_examples(self):
        prompt = build_scratch_prompt(LSTMAcceptor().config)
        self.assertIn("dense-weight-program-v1", prompt)
        self.assertIn("lstm.weight_ih_l0", prompt)
        self.assertNotIn("source_checkpoint_sha256", prompt)
        self.assertNotIn("ADAPTATION DIAGNOSTICS", prompt)

    def test_one_shot_materializes_every_weight_without_source_checkpoint(self):
        output = self.root / "scratch"
        client = StaticResponseClient([json.dumps(self.dense_program())])
        result = run_scratch_one_shot(
            self.dataset,
            output,
            client,
            ScratchHarnessSettings(run_id="scratch-test", seed=167),
        )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["generated_parameter_count"], 2163)
        self.assertIsNone(result["source_checkpoint_sha256"])
        self.assertTrue((output / "generated_checkpoint.pt").is_file())
        record = json.loads((output / "run_record.json").read_text())
        self.assertEqual(record["condition"], "weight_generated")
        self.assertEqual(record["visible_splits"], [])

    def test_missing_tensor_is_rejected_and_preserved(self):
        program = self.dense_program()
        del program["tensors"]["classifier.bias"]
        output = self.root / "bad"
        with self.assertRaisesRegex(ValueError, "tensor mismatch"):
            run_scratch_one_shot(
                self.dataset,
                output,
                StaticResponseClient([json.dumps(program)]),
                ScratchHarnessSettings(run_id="bad-test"),
            )
        status = json.loads((output / "status.json").read_text())
        self.assertEqual(status["status"], "failed")


if __name__ == "__main__":
    unittest.main()

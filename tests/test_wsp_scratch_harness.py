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

    def test_scratch_prompt_versions_describe_their_input_framing(self):
        config = LSTMAcceptor().config
        for zero_default in (False, True):
            with self.subTest(zero_default=zero_default):
                prompt = build_scratch_prompt(config, zero_default=zero_default)
                self.assertIn("no BOS or EOS", prompt)
                self.assertIn("after the final bracket", prompt)
                legacy = build_scratch_prompt(
                    config, zero_default=zero_default, prompt_version="framed-v1"
                )
                self.assertIn(
                    "Sequences include BOS and EOS" if zero_default
                    else "Inputs include <bos> and <eos>",
                    legacy,
                )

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
        self.assertEqual(record["configuration"]["prompt_version"], "raw-brackets-v2")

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

    def test_zero_default_expands_to_complete_state_and_rejects_duplicates(self):
        from dyck.weight_editing import load_checkpoint

        program = self.dense_program()
        program.update(format_version="zero-default-weight-program-v1", default_value=0)
        program["tensors"] = {name: [] for name in program["tensors"]}
        program["tensors"]["classifier.bias"] = [[0, -1.0]]
        program["tensors"]["lstm.weight_ih_l0"] = [[12, 2.0]]
        settings = ScratchHarnessSettings(run_id="zero-default-test", zero_default=True)
        output = self.root / "compact"
        result = run_scratch_one_shot(
            self.dataset, output, StaticResponseClient([json.dumps(program)]), settings,
        )
        model, metadata = load_checkpoint(output / "generated_checkpoint.pt")
        self.assertEqual(result["generated_parameter_count"], 2163)
        self.assertEqual(metadata["generation_protocol"], program["format_version"])
        self.assertEqual(model.classifier.bias.item(), -1.0)
        self.assertEqual(model.lstm.weight_ih_l0.flatten()[12].item(), 2.0)
        self.assertEqual(sum(t.count_nonzero().item() for t in model.state_dict().values()), 2)

        program["tensors"]["lstm.weight_ih_l0"].append([12, 1.0])
        with self.assertRaisesRegex(ValueError, "duplicate index"):
            run_scratch_one_shot(
                self.dataset, self.root / "duplicate",
                StaticResponseClient([json.dumps(program)]), settings,
            )


if __name__ == "__main__":
    unittest.main()

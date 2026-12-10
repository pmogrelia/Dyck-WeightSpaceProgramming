import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch model extra is not installed")
class WSPHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, GRUAcceptor, LSTMAcceptor, save_checkpoint, sha256_file
        global build_adaptation_diagnostics, HarnessSettings
        global extract_unique_edit, run_one_shot, run_tool_assisted
        global StaticResponseClient
        import torch
        from dyck.gru_acceptor import GRUAcceptor
        from dyck.lstm_acceptor import LSTMAcceptor
        from dyck.weight_editing import save_checkpoint, sha256_file
        from dyck.wsp_diagnostics import build_adaptation_diagnostics
        from dyck.wsp_harness import (
            HarnessSettings,
            extract_unique_edit,
            run_one_shot,
            run_tool_assisted,
        )
        from dyck.wsp_provider import StaticResponseClient

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.dataset = Path("data/master/v1").resolve()
        self.checkpoint = self.root / "source.pt"
        torch.manual_seed(167)
        self.model = LSTMAcceptor()
        save_checkpoint(
            self.checkpoint,
            self.model,
            {
                "dataset_manifest_sha256": sha256_file(self.dataset / "manifest.json"),
                "seed": 167,
            },
        )
        self.source_hash = sha256_file(self.checkpoint)
        self.new_bias = float(self.model.classifier.bias[0].item()) + 0.25

    def tearDown(self):
        self.temporary.cleanup()

    def edit(self):
        return {
            "format_version": "sparse-weight-edit-v1",
            "source_checkpoint_sha256": self.source_hash,
            "rationale": "controlled test edit",
            "edits": [
                {
                    "parameter": "classifier.bias",
                    "updates": [{"flat_index": 0, "new_value": self.new_bias}],
                }
            ],
        }

    def action(self, name, **values):
        return {"format_version": "wsp-action-v1", "action": name, **values}

    def test_adaptation_diagnostics_are_deterministic_and_scoped(self):
        first = build_adaptation_diagnostics(self.checkpoint, self.dataset)
        second = build_adaptation_diagnostics(self.checkpoint, self.dataset)
        self.assertEqual(first, second)
        self.assertEqual(first["split"], "adaptation")
        self.assertEqual(first["stage"], "weight_editing")
        self.assertEqual(len(first["predictions"]), 135)
        self.assertEqual({row["label"] for row in first["predictions"]}, {0, 1})

    def test_extract_unique_edit_rejects_ambiguous_response(self):
        value = json.dumps(self.edit())
        with self.assertRaises(ValueError):
            extract_unique_edit(value + "\n" + value)

    def test_harness_rejects_non_lstm_source_checkpoint(self):
        gru_checkpoint = self.root / "gru.pt"
        save_checkpoint(
            gru_checkpoint,
            GRUAcceptor(),
            {"dataset_manifest_sha256": sha256_file(self.dataset / "manifest.json")},
        )
        output = self.root / "wrong-architecture"
        with self.assertRaisesRegex(ValueError, "shared LSTMAcceptor baseline"):
            run_one_shot(
                gru_checkpoint,
                self.dataset,
                output,
                StaticResponseClient([json.dumps(self.edit())]),
                HarnessSettings(run_id="wrong-architecture-test"),
            )
        self.assertFalse(output.exists())

    def test_one_shot_end_to_end_with_static_provider(self):
        output = self.root / "one-shot"
        client = StaticResponseClient([json.dumps(self.edit())])
        result = run_one_shot(
            self.checkpoint,
            self.dataset,
            output,
            client,
            HarnessSettings(run_id="one-shot-test", max_changed_fraction=0.01),
        )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["changed_parameter_count"], 1)
        self.assertTrue((output / "edited_checkpoint.pt").is_file())
        record = json.loads((output / "run_record.json").read_text())
        self.assertEqual(record["visible_splits"], ["adaptation"])
        self.assertEqual(record["editing_provider"], "static")

    def test_one_shot_failure_is_preserved(self):
        output = self.root / "failed"
        client = StaticResponseClient(["no edit here"])
        with self.assertRaises(ValueError):
            run_one_shot(
                self.checkpoint,
                self.dataset,
                output,
                client,
                HarnessSettings(run_id="failed-test"),
            )
        status = json.loads((output / "status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertTrue((output / "response.txt").is_file())

    def test_tool_assisted_submit_evaluate_finalize(self):
        responses = [
            json.dumps(self.action("submit_edit", edit=self.edit())),
            json.dumps(self.action("evaluate")),
            json.dumps(self.action("finalize")),
        ]
        output = self.root / "tool"
        result = run_tool_assisted(
            self.checkpoint,
            self.dataset,
            output,
            StaticResponseClient(responses),
            HarnessSettings(run_id="tool-test", max_changed_fraction=0.01),
            max_passes=1,
            max_turns=4,
        )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["passes_used"], 1)
        self.assertEqual(result["turns_used"], 3)
        self.assertTrue((output / "final_edit.json").is_file())
        state = json.loads((output / "session_state.json").read_text())
        self.assertTrue(state["finalized"])
        events = [json.loads(line) for line in (output / "tool_calls.jsonl").read_text().splitlines()]
        self.assertEqual([event["action"]["action"] for event in events], ["submit_edit", "evaluate", "finalize"])

    def test_tool_assisted_rejects_bad_action_and_continues(self):
        responses = [
            "not a structured action",
            json.dumps(self.action("submit_edit", edit=self.edit())),
            json.dumps(self.action("finalize")),
        ]
        output = self.root / "tool-rejection"
        result = run_tool_assisted(
            self.checkpoint,
            self.dataset,
            output,
            StaticResponseClient(responses),
            HarnessSettings(run_id="tool-rejection-test", max_changed_fraction=0.01),
            max_passes=1,
            max_turns=3,
        )
        self.assertEqual(result["status"], "complete")
        events = [
            json.loads(line)
            for line in (output / "tool_calls.jsonl").read_text().splitlines()
        ]
        self.assertFalse(events[0]["accepted"])
        self.assertEqual(events[0]["passes_used"], 0)
        self.assertTrue(events[1]["accepted"])

    def test_tool_assisted_v3_requires_four_distinct_traces_and_evaluations(self):
        diagnostics = build_adaptation_diagnostics(self.checkpoint, self.dataset)
        negatives = [row for row in diagnostics["predictions"]
                     if row["corruption_type"] == "closing_order"][:4]
        traces = [self.action("trace_pair", negative_example_id=row["example_id"])
                  for row in negatives]
        candidates = []
        for index in range(4):
            edit = self.edit()
            edit["edits"][0]["updates"][0]["new_value"] += index / 10
            candidates.extend([self.action("submit_edit", edit=edit), self.action("evaluate")])
        actions = [
            self.action("submit_edit", edit=self.edit()),
            self.action("trace_pair", negative_example_id="outside-adaptation"), traces[0], traces[0],
            *traces[1:], *candidates[:2], self.action("evaluate"),
            self.action("finalize", candidate_index=1), *candidates[2:],
            self.action("finalize", candidate_index=1),
        ]
        output = self.root / "tool-v3"
        result = run_tool_assisted(
            self.checkpoint, self.dataset, output,
            StaticResponseClient([json.dumps(action) for action in actions]),
            HarnessSettings(run_id="tool-v3-test"), max_passes=4,
            max_traces=4, require_full_budget=True,
        )
        self.assertEqual(result["condition"], "tool_assisted_wsp_v3")
        self.assertEqual((result["traces_used"], result["passes_used"]), (4, 4))
        self.assertEqual(result["selected_candidate_index"], 1)
        self.assertEqual(json.loads((output / "final_edit.json").read_text()), self.edit())
        events = [json.loads(line) for line in (output / "tool_calls.jsonl").read_text().splitlines()]
        failed = [event["action"]["action"] for event in events if not event["accepted"]]
        self.assertEqual(failed, ["submit_edit", "trace_pair", "trace_pair", "evaluate", "finalize"])
        trace = next(e["result"]["trace"] for e in events
                     if e["accepted"] and e["action"]["action"] == "trace_pair")
        self.assertAlmostEqual(trace["invalid"]["final_logit"], negatives[0]["logit"], places=5)
        self.assertEqual(len(trace["invalid"]["steps"]), len(negatives[0]["token_ids"]))
        self.assertEqual(trace["valid"]["label"], 1)
        feedback = [e["result"] for e in events if e["accepted"] and e["action"]["action"] == "evaluate"]
        self.assertAlmostEqual(feedback[0]["matched_margins"]["mean_margin"],
                               feedback[0]["source_matched_margins"]["mean_margin"], places=5)

    def test_tool_assisted_resume_preserves_state_and_budget(self):
        responses = [
            json.dumps(self.action("submit_edit", edit=self.edit())),
            json.dumps(self.action("evaluate")),
            json.dumps(self.action("finalize")),
        ]
        output = self.root / "tool-resume"
        settings = HarnessSettings(run_id="tool-resume-test", max_changed_fraction=0.01)
        with self.assertRaises(RuntimeError):
            run_tool_assisted(
                self.checkpoint,
                self.dataset,
                output,
                StaticResponseClient(responses[:1]),
                settings,
                max_passes=1,
                max_turns=4,
            )
        result = run_tool_assisted(
            self.checkpoint,
            self.dataset,
            output,
            StaticResponseClient(responses),
            settings,
            max_passes=1,
            max_turns=4,
            resume=True,
        )
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["passes_used"], 1)
        self.assertEqual(result["turns_used"], 3)


if __name__ == "__main__":
    unittest.main()

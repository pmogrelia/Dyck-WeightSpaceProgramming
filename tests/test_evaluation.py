

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from dyck.evaluation import (
    PROTOCOL_DATASET_MANIFEST_SHA256,
    auroc,
    build_prediction_rows,
    evaluate,
    load_evaluation_split,
    shallow_rule_accepts,
    split_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "data" / "master" / "v1"
TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
NUMPY_AVAILABLE = importlib.util.find_spec("numpy") is not None


def _row(pair, family, label, correct, depth=1, length=4, probability=None):
    prediction = label if correct else 1 - label
    return {
        "correct": correct,
        "corruption_type": family,
        "example_id": "{}-{}".format(pair, family),
        "label": label,
        "length": length,
        "logit": None,
        "pair_id": pair,
        "prediction": prediction,
        "probability_valid": float(prediction) if probability is None else probability,
        "reference_depth": depth,
        "split": "validation",
    }


def _group(pair, wrong=(), depth=1):
    families = ["valid", "closing_order", "mismatched_close", "premature_close", "unclosed"]
    return [
        _row(pair, family, int(family == "valid"), family not in wrong, depth=depth)
        for family in families
    ]


class MetricTests(unittest.TestCase):
    def test_balanced_closing_order_and_pair_group_accuracy(self):
        rows = _group("a") + _group("b", wrong=("closing_order",)) + _group("c", wrong=("valid",))
        metrics = split_metrics(rows)
        self.assertAlmostEqual(metrics["valid_recall"], 2 / 3)
        self.assertAlmostEqual(metrics["invalid_recall"], 11 / 12)
        self.assertAlmostEqual(metrics["balanced_accuracy"], (2 / 3 + 11 / 12) / 2)
        self.assertAlmostEqual(metrics["closing_order_accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["pair_group_accuracy"], 1 / 3)
        self.assertEqual(metrics["pair_groups"], 3)
        self.assertEqual(metrics["family_counts"]["unclosed"], 3)

    def test_breakdowns_flag_low_count_cells(self):
        rows = _group("a", depth=1) + _group("b", depth=2)
        metrics = split_metrics(rows)
        self.assertEqual(sorted(metrics["by_depth"]), ["1", "2"])
        self.assertTrue(metrics["by_depth"]["1"]["low_count"])

    def test_auroc_handles_ties_and_extremes(self):
        self.assertEqual(auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertEqual(auroc([0, 1], [0.5, 0.5]), 0.5)
        self.assertIsNone(auroc([1, 1], [0.2, 0.3]))

    def test_threshold_is_inclusive(self):
        examples = load_evaluation_split(MASTER, "validation")[:1]
        rows = build_prediction_rows("validation", examples, [0.5], 0.5)
        self.assertEqual(rows[0]["prediction"], 1)


class AccessTests(unittest.TestCase):
    def test_only_evaluation_splits_can_be_loaded(self):
        for split in ("base_train", "adaptation"):
            with self.assertRaises(PermissionError):
                load_evaluation_split(MASTER, split)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def _reference(self, name):
        return evaluate(
            output_dir=self.root / name, dataset_dir=MASTER,
            splits=["validation"], reference=name,
        )["metrics"]["validation"]

    def test_shallow_rule_ignores_nesting(self):
        self.assertTrue(shallow_rule_accepts(list("([)]")))
        self.assertFalse(shallow_rule_accepts(list(")(")))

    def test_oracle_scores_perfectly(self):
        metrics = self._reference("oracle")
        self.assertEqual(metrics["balanced_accuracy"], 1.0)
        self.assertEqual(metrics["pair_group_accuracy"], 1.0)

    def test_shallow_rule_fails_only_closing_order(self):
        metrics = self._reference("shallow_rule")
        self.assertEqual(metrics["closing_order_accuracy"], 0.0)
        for family in ("valid", "mismatched_close", "premature_close", "unclosed"):
            self.assertEqual(metrics["family_accuracy"][family], 1.0)
        self.assertEqual(metrics["balanced_accuracy"], 0.875)

    def test_outputs_are_written_once(self):
        self._reference("majority")
        output = self.root / "majority"
        for name in ("predictions.jsonl", "metrics.json", "provenance.json"):
            self.assertTrue((output / name).exists())
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(provenance["dataset_manifest_sha256"], PROTOCOL_DATASET_MANIFEST_SHA256)
        with self.assertRaises(FileExistsError):
            self._reference("majority")

    def test_wrong_dataset_hash_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(
                output_dir=self.root / "x", dataset_dir=MASTER, splits=["validation"],
                reference="oracle", expected_dataset_sha256="0" * 64,
            )


@unittest.skipUnless(TORCH_AVAILABLE and NUMPY_AVAILABLE, "needs torch and numpy")
class ModelConditionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from dyck.lstm_acceptor import LSTMAcceptor
        from dyck.weight_editing import apply_sparse_edit, save_checkpoint, sha256_file

        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.baselines = {}
        cls.fine_tuned = {}
        cls.wsp_dirs = {}
        for seed in (1, 2):
            torch.manual_seed(seed)
            baseline = cls.root / "baseline{}.pt".format(seed)
            save_checkpoint(baseline, LSTMAcceptor(), {"condition": "baseline", "seed": seed})
            cls.baselines[seed] = baseline
            baseline_hash = sha256_file(baseline)

            model = LSTMAcceptor()
            with torch.no_grad():
                model.classifier.bias.add_(0.5)
            tuned = cls.root / "fine_tuned{}.pt".format(seed)
            save_checkpoint(tuned, model, {"source_checkpoint_sha256": baseline_hash})
            cls.fine_tuned[seed] = tuned


            run_dir = cls.root / "wsp{}".format(seed)
            run_dir.mkdir()
            edit = {
                "format_version": "sparse-weight-edit-v1",
                "source_checkpoint_sha256": baseline_hash,
                "rationale": "test",
                "edits": [{"parameter": "classifier.bias",
                           "updates": [{"flat_index": 0, "new_value": 0.25}]}],
            }
            (run_dir / "edit.json").write_text(json.dumps(edit))
            report = apply_sparse_edit(baseline, run_dir / "edit.json",
                                       run_dir / "edited_checkpoint.pt")
            (run_dir / "edit_report.json").write_text(json.dumps(report))
            (run_dir / "status.json").write_text(json.dumps(
                {"condition": "one_shot_wsp", "run_id": "t{}".format(seed), "status": "complete"}
            ))
            cls.wsp_dirs[seed] = run_dir

        cls.failed_dir = cls.root / "wsp_failed"
        cls.failed_dir.mkdir()
        (cls.failed_dir / "status.json").write_text(json.dumps(
            {"condition": "one_shot_wsp", "run_id": "f", "status": "failed", "error": "x"}
        ))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _evaluate(self, name, **kwargs):
        return evaluate(output_dir=self.root / "results" / name, dataset_dir=MASTER,
                        splits=["validation"], **kwargs)

    def test_lineage_is_enforced(self):
        with self.assertRaisesRegex(ValueError, "descend"):
            self._evaluate("bad_ft", condition="fine_tuned", seed=1,
                           checkpoint=self.fine_tuned[2], baseline_checkpoint=self.baselines[1])
        with self.assertRaisesRegex(ValueError, "descend"):
            self._evaluate("bad_wsp", condition="wsp_one_shot", seed=1, attempt="a1",
                           wsp_run_dir=self.wsp_dirs[2], baseline_checkpoint=self.baselines[1])
        with self.assertRaisesRegex(ValueError, "tool_assisted"):
            self._evaluate("bad_mode", condition="wsp_tool_assisted", seed=1, attempt="a1",
                           wsp_run_dir=self.wsp_dirs[1], baseline_checkpoint=self.baselines[1])

    def test_failed_attempt_is_scored_as_source(self):
        result = self._evaluate("failed", condition="wsp_one_shot", seed=1, attempt="a2",
                                wsp_run_dir=self.failed_dir,
                                baseline_checkpoint=self.baselines[1])
        provenance = result["provenance"]
        self.assertTrue(provenance["edit_failed"])
        from dyck.weight_editing import sha256_file
        self.assertEqual(provenance["checkpoint_sha256"], sha256_file(self.baselines[1]))

    def test_full_pipeline_and_aggregation(self):
        from dyck.aggregation import aggregate, discover_runs, write_outputs

        results = self.root / "pipeline"
        for seed in (1, 2):
            common = dict(dataset_dir=MASTER, splits=["validation"], seed=seed)
            evaluate(output_dir=results / "b{}".format(seed), condition="baseline",
                     checkpoint=self.baselines[seed], **common)
            evaluate(output_dir=results / "f{}".format(seed), condition="fine_tuned",
                     checkpoint=self.fine_tuned[seed],
                     baseline_checkpoint=self.baselines[seed], **common)
            evaluate(output_dir=results / "w{}".format(seed), condition="wsp_one_shot",
                     attempt="a1", wsp_run_dir=self.wsp_dirs[seed],
                     baseline_checkpoint=self.baselines[seed], **common)
        evaluate(output_dir=results / "w1_failed", condition="wsp_one_shot", seed=1,
                 attempt="a2", wsp_run_dir=self.failed_dir,
                 baseline_checkpoint=self.baselines[1], dataset_dir=MASTER,
                 splits=["validation"])
        evaluate(output_dir=results / "oracle", reference="oracle", dataset_dir=MASTER,
                 splits=["validation"])

        summary = aggregate(discover_runs(results), resamples=200)
        cell = summary["conditions"]["baseline"]["validation"]
        self.assertEqual(cell["seeds"], ["1", "2"])
        expected = sum(
            json.loads((results / "b{}".format(s) / "metrics.json").read_text())
            ["validation"]["balanced_accuracy"] for s in (1, 2)
        ) / 2
        self.assertAlmostEqual(cell["balanced_accuracy"]["mean"], expected, places=5)
        low, high = cell["balanced_accuracy"]["ci95"]
        self.assertLessEqual(low, high)
        oracle = summary["conditions"]["reference:oracle"]["validation"]
        self.assertEqual(oracle["balanced_accuracy"]["ci95"], [1.0, 1.0])
        self.assertEqual(summary["conditions"]["wsp_one_shot"]["validation"]
                         ["attempts_per_seed"], {"1": 2, "2": 1})
        self.assertEqual(summary["wsp"]["wsp_one_shot"]["failed_attempts"], 1)
        self.assertIn("fine_tuned", summary["paired_differences"])
        written = write_outputs(summary, self.root / "summary", figures=False)
        self.assertIn("tables.md", written)


@unittest.skipUnless(NUMPY_AVAILABLE, "needs numpy")
class BootstrapTests(unittest.TestCase):
    def test_identical_conditions_have_zero_difference(self):
        import numpy as np

        from dyck.aggregation import bootstrap_weights, group_counts, primary_metrics, verdict

        rows = _group("a") + _group("b", wrong=("closing_order",)) + _group("c")
        counts = group_counts(rows, ["a", "b", "c"])
        weights = bootstrap_weights(3, 500, 167)
        self.assertTrue(np.all(weights.sum(axis=1) == 3))
        values = primary_metrics(counts, weights)["closing_order_accuracy"]
        self.assertTrue(np.all((values >= 0) & (values <= 1)))
        self.assertEqual(verdict(0.0, [0.0, 0.0]), "comparable")
        self.assertEqual(verdict(0.05, [0.01, 0.09]), "improvement")
        self.assertEqual(verdict(-0.05, [-0.09, -0.01]), "harm")
        self.assertEqual(verdict(0.01, [-0.05, 0.07]), "no clear difference")


if __name__ == "__main__":
    unittest.main()

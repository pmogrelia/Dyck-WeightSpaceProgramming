"""Rebuild and score the published seed-167 comparison without API calls."""

import argparse
import csv
import json
from pathlib import Path

from dyck.evaluation import WSP_EDIT_REPORT_FILES, WSP_HARNESS_CONDITION, evaluate
from dyck.weight_editing import apply_sparse_edit
from dyck.wsp_provider import StaticResponseClient
from dyck.wsp_scratch_harness import ScratchHarnessSettings, run_scratch_one_shot


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "results" / "final_comparison"
METRICS = ("balanced_accuracy", "closing_order_accuracy", "accuracy", "valid_recall", "invalid_recall")


def replay_repair(spec, source, output_dir):
    output_dir.mkdir()
    condition = spec["condition"]
    report = apply_sparse_edit(
        source, BUNDLE / spec["repair_edit"], output_dir / "edited_checkpoint.pt"
    )
    for field in ("changed_parameter_count", "edit_sha256"):
        if report[field] != spec["original_run"][field]:
            raise ValueError(f"{spec['id']}: archived edit {field} does not match")
    status = {"condition": WSP_HARNESS_CONDITION[condition], "status": "complete",
              "run_id": spec["id"]}
    for name, data in (("status.json", status), (WSP_EDIT_REPORT_FILES[condition], report)):
        (output_dir / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def match_scores(label, metrics, expected_rows):
    if set(metrics) != set(expected_rows):
        raise ValueError(f"{label}: evaluated splits differ from the published scores")
    for split, scores in metrics.items():
        expected = expected_rows[split]
        if scores["count"] != int(expected["count"]):
            raise ValueError(f"{label}, {split}: example count differs")
        for name in METRICS:
            if abs(scores[name] - float(expected[name])) > 1e-7:
                raise ValueError(f"{label}, {split}: replayed {name} differs from the published score")


def read_predictions(path):
    with path.open(encoding="utf-8") as handle:
        rows = (json.loads(line) for line in handle)
        return {row["example_id"]: row["prediction"] for row in rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for replay outputs")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("use a fresh output directory")

    manifest = json.loads((BUNDLE / "replay_manifest.json").read_text(encoding="utf-8"))
    baseline = BUNDLE / manifest["baseline_checkpoint"]
    with (BUNDLE / "scores.csv").open(newline="", encoding="utf-8") as handle:
        expected = {}
        for row in csv.DictReader(handle):
            expected.setdefault(row["condition"], {})[row["split"]] = row

    args.output_dir.mkdir(parents=True)
    dataset = ROOT / "data" / "master" / "v1"
    evaluations = args.output_dir / "evaluation"
    generations = args.output_dir / "runs"
    generations.mkdir()
    verified = set()
    for spec in manifest["runs"]:
        run_id = spec["id"]
        condition = spec.get("condition")
        run_dir = generations / run_id
        options = dict(output_dir=evaluations / run_id, dataset_dir=dataset,
                       condition=condition, reference=spec.get("reference"))
        if condition:
            options["seed"] = manifest["seed"]
        if "checkpoint" in spec:
            options["checkpoint"] = BUNDLE / spec["checkpoint"]
            if condition != "baseline":
                options["baseline_checkpoint"] = baseline
        elif "weight_program" in spec:
            run_scratch_one_shot(
                dataset, run_dir, StaticResponseClient.from_file(BUNDLE / spec["weight_program"]),
                ScratchHarnessSettings(run_id=run_id, seed=manifest["seed"], zero_default=True,
                                       prompt_version=spec["prompt_version"]),
            )
            options.update(wsp_run_dir=run_dir, attempt=run_id)
        elif "repair_edit" in spec:
            replay_repair(spec, baseline, run_dir)
            options.update(wsp_run_dir=run_dir, attempt=run_id, baseline_checkpoint=baseline)

        metrics = evaluate(**options)["metrics"]
        label = spec["label"]
        if "verify_same_predictions_as" in spec:
            control_predictions = read_predictions(evaluations / run_id / "predictions.jsonl")
            for repair_id in spec["verify_same_predictions_as"]:
                repair_predictions = read_predictions(evaluations / repair_id / "predictions.jsonl")
                if control_predictions != repair_predictions:
                    raise ValueError(f"{label}: predictions differ from {repair_id}")
        else:
            match_scores(label, metrics, expected[label])
            verified.add(label)
        print(f"Verified {label}")

    if verified != set(expected):
        raise ValueError("the replay did not cover every condition in scores.csv")
    print(
        f"Verified {len(verified)} paper conditions on all four V1 test splits "
        "and the bias-only control."
    )


if __name__ == "__main__":
    main()

import json
import random
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .acceptor import AcceptorExample, load_acceptor_examples
from .io import verify_dataset_directory
from .language import CLOSE_TOKENS, OPEN_TOKENS, validate
from .protocol import SEALED_TEST_SPLITS
from .vocabulary import decode_ids

EVALUATOR_VERSION = "dyck-evaluation-v1"
PROTOCOL_DOCUMENT = "docs/evaluation_protocol.md"


PROTOCOL_DATASET_MANIFEST_SHA256 = (
    "72180ab8110ad7125636f0b542425b81dda5c49a47b7c5b515dceac29eae051b"
)

DEFAULT_THRESHOLD = 0.5

LOW_COUNT_PAIR_GROUPS = 10

MODEL_CONDITIONS = (
    "baseline",
    "fine_tuned",
    "bias_only",
    "wsp_one_shot",
    "wsp_one_shot_scratch",
    "wsp_tool_assisted",
    "wsp_tool_assisted_v3",
)
REFERENCE_BASELINES = ("majority", "random", "shallow_rule", "oracle")
CORRUPTION_FAMILIES = ("closing_order", "mismatched_close", "premature_close", "unclosed")
FAMILIES = ("valid",) + CORRUPTION_FAMILIES


WSP_HARNESS_CONDITION = {
    "wsp_one_shot": "one_shot_wsp",
    "wsp_one_shot_scratch": "one_shot_scratch_wsp",
    "wsp_tool_assisted": "tool_assisted_wsp",
    "wsp_tool_assisted_v3": "tool_assisted_wsp_v3",
}
WSP_EDIT_REPORT_FILES = {
    "wsp_one_shot": "edit_report.json",
    "wsp_one_shot_scratch": "generation_report.json",
    "wsp_tool_assisted": "final_edit_report.json",
    "wsp_tool_assisted_v3": "final_edit_report.json",
}


STAGE_FOR_SPLIT = {split: "final_evaluation" for split in SEALED_TEST_SPLITS}
STAGE_FOR_SPLIT["validation"] = "model_selection"

RANDOM_REFERENCE_SEED = 167
RANDOM_REFERENCE_VALID_RATE = 0.2





def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 8)


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    return _rounded(numerator / denominator) if denominator else None


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_commit(directory: Path) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(directory),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, value: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def load_evaluation_split(dataset_dir: Path, split: str) -> List[AcceptorExample]:
    """Load one split through the only stage permitted to read it."""

    if split not in STAGE_FOR_SPLIT:
        raise PermissionError(
            "evaluation may read only {} (got {!r})".format(
                ", ".join(sorted(STAGE_FOR_SPLIT)), split
            )
        )
    examples = load_acceptor_examples(
        Path(dataset_dir) / "records.jsonl", split=split, stage=STAGE_FOR_SPLIT[split]
    )
    return sorted(examples, key=lambda example: example.example_id)


def check_dataset(dataset_dir: Path, expected_sha256: Optional[str]) -> str:
    """Verify dataset integrity and, if given, the protocol manifest hash."""

    audit = verify_dataset_directory(Path(dataset_dir))
    if not audit["passed"]:
        raise ValueError("dataset failed verification: " + "; ".join(audit["errors"]))
    manifest_hash = sha256_file(Path(dataset_dir) / "manifest.json")
    if expected_sha256 is not None and manifest_hash != expected_sha256:
        raise ValueError(
            "dataset manifest hash {} does not match the protocol hash {}".format(
                manifest_hash, expected_sha256
            )
        )
    return manifest_hash


def shallow_rule_accepts(tokens: Sequence[str]) -> bool:
    """Accept using bracket counts and end tokens only, never a stack."""

    if not tokens:
        return False
    return (
        tokens.count("(") == tokens.count(")")
        and tokens.count("[") == tokens.count("]")
        and tokens[0] in OPEN_TOKENS
        and tokens[-1] in CLOSE_TOKENS
    )


def reference_probabilities(
    name: str, examples: Sequence[AcceptorExample]
) -> List[float]:
    """Return P(valid) in {0, 1} for one reference baseline."""

    if name == "majority":
        return [0.0 for _ in examples]
    if name == "random":
        rng = random.Random(RANDOM_REFERENCE_SEED)
        return [
            1.0 if rng.random() < RANDOM_REFERENCE_VALID_RATE else 0.0 for _ in examples
        ]
    if name == "shallow_rule":
        return [
            1.0 if shallow_rule_accepts(decode_ids(example.token_ids)) else 0.0
            for example in examples
        ]
    if name == "oracle":
        return [
            1.0 if validate(decode_ids(example.token_ids)).is_valid else 0.0
            for example in examples
        ]
    raise ValueError("unknown reference baseline: {!r}".format(name))


def checkpoint_logits(
    checkpoint_path: Path, examples: Sequence[AcceptorExample], batch_size: int = 256
) -> Tuple[List[float], Any]:
    """Run a saved acceptor and return one raw logit per example."""

    import torch

    from .acceptor import batch_examples
    from .lstm_acceptor import collate_acceptor_batch
    from .weight_editing import load_checkpoint

    model, metadata = load_checkpoint(checkpoint_path)
    model.eval()
    logits: List[float] = []
    with torch.no_grad():
        for batch in batch_examples(list(examples), batch_size):
            input_ids, lengths, _ = collate_acceptor_batch(batch)
            logits.extend(float(value) for value in model(input_ids, lengths).tolist())
    return logits, (model, metadata)


def _sigmoid(value: float) -> float:
    import math

    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def build_prediction_rows(
    split: str,
    examples: Sequence[AcceptorExample],
    probabilities: Sequence[float],
    threshold: float,
    logits: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    if len(probabilities) != len(examples):
        raise ValueError("one probability is required per example")
    rows = []
    for index, example in enumerate(examples):
        probability = float(probabilities[index])
        prediction = int(probability >= threshold)
        rows.append(
            {
                "correct": prediction == example.label,
                "corruption_type": example.corruption_type,
                "example_id": example.example_id,
                "label": example.label,
                "length": example.length,
                "logit": None if logits is None else _rounded(logits[index]),
                "pair_id": example.pair_id,
                "prediction": prediction,
                "probability_valid": _rounded(probability),
                "reference_depth": example.reference_depth,
                "split": split,
            }
        )
    return rows



def auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Mann-Whitney AUROC with average ranks for ties."""

    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and scores[order[end + 1]] == scores[order[start]]:
            end += 1
        average_rank = (start + end) / 2 + 1
        for position in range(start, end + 1):
            ranks[order[position]] = average_rank
        start = end + 1
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    statistic = positive_rank_sum - positives * (positives + 1) / 2
    return _rounded(statistic / (positives * negatives))


def _core_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [row for row in rows if row["label"] == 1]
    invalid = [row for row in rows if row["label"] == 0]
    valid_recall = _ratio(sum(row["correct"] for row in valid), len(valid))
    invalid_recall = _ratio(sum(row["correct"] for row in invalid), len(invalid))
    balanced = (
        _rounded((valid_recall + invalid_recall) / 2)
        if valid_recall is not None and invalid_recall is not None
        else None
    )
    closing = [row for row in rows if row["corruption_type"] == "closing_order"]
    return {
        "balanced_accuracy": balanced,
        "closing_order_accuracy": _ratio(sum(row["correct"] for row in closing), len(closing)),
        "count": len(rows),
        "invalid_recall": invalid_recall,
        "pair_groups": len({row["pair_id"] for row in rows}),
        "valid_recall": valid_recall,
    }


def _pair_group_accuracy(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    groups: Dict[str, List[bool]] = defaultdict(list)
    for row in rows:
        groups[row["pair_id"]].append(bool(row["correct"]))
    return _ratio(sum(all(values) for values in groups.values()), len(groups))


def _breakdown(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row[key])].append(row)
    result = {}
    for value in sorted(grouped):
        cell = _core_metrics(grouped[value])
        cell["low_count"] = cell["pair_groups"] < LOW_COUNT_PAIR_GROUPS
        result[str(value)] = cell
    return result


def split_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Every Section 5 metric for the rows of one split."""

    if not rows:
        raise ValueError("cannot score an empty split")
    metrics = _core_metrics(rows)
    family_accuracy = {}
    family_counts = {}
    for family in FAMILIES:
        members = [row for row in rows if row["corruption_type"] == family]
        family_counts[family] = len(members)
        family_accuracy[family] = _ratio(sum(row["correct"] for row in members), len(members))
    metrics.update(
        {
            "accuracy": _ratio(sum(row["correct"] for row in rows), len(rows)),
            "auroc": auroc(
                [row["label"] for row in rows],
                [row["probability_valid"] for row in rows],
            ),
            "by_depth": _breakdown(rows, "reference_depth"),
            "by_length": _breakdown(rows, "length"),
            "family_accuracy": family_accuracy,
            "family_counts": family_counts,
            "pair_group_accuracy": _pair_group_accuracy(rows),
        }
    )
    return metrics



def resolve_model_condition(
    condition: str,
    *,
    checkpoint: Optional[Path] = None,
    wsp_run_dir: Optional[Path] = None,
    baseline_checkpoint: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return the checkpoint to score plus lineage and WSP metadata.

    Enforces the shared-source requirement: every adapted condition must
    descend from the given baseline checkpoint. A failed WSP attempt is scored
    as its unmodified source checkpoint and flagged ``edit_failed``.
    """

    from .weight_editing import load_checkpoint

    if condition not in MODEL_CONDITIONS:
        raise ValueError("unknown model condition: {!r}".format(condition))
    resolved: Dict[str, Any] = {"edit_failed": False, "wsp": None}

    if condition == "baseline":
        if checkpoint is None or wsp_run_dir is not None:
            raise ValueError("baseline requires --checkpoint only")
        resolved["checkpoint"] = Path(checkpoint)
        resolved["source_checkpoint_sha256"] = None
        return resolved

    if condition == "wsp_one_shot_scratch":
        if baseline_checkpoint is not None:
            raise ValueError("wsp_one_shot_scratch must not receive --baseline-checkpoint")
        resolved["source_checkpoint_sha256"] = None
    elif baseline_checkpoint is None:
        raise ValueError("{} requires --baseline-checkpoint".format(condition))
    else:
        baseline_hash = sha256_file(baseline_checkpoint)
        resolved["source_checkpoint_sha256"] = baseline_hash

    if condition in {"fine_tuned", "bias_only"}:
        if checkpoint is None or wsp_run_dir is not None:
            raise ValueError(f"{condition} requires --checkpoint only")
        _, metadata = load_checkpoint(checkpoint)
        if metadata.get("source_checkpoint_sha256") != baseline_hash:
            raise ValueError(
                "fine-tuned checkpoint does not descend from the given baseline"
            )
        if condition == "bias_only" and metadata.get("condition") != "bias_only":
            raise ValueError("expected a bias-only checkpoint")
        resolved["checkpoint"] = Path(checkpoint)
        return resolved

    
    if wsp_run_dir is None or checkpoint is not None:
        raise ValueError("{} requires --wsp-run-dir only".format(condition))
    run_dir = Path(wsp_run_dir)
    status_path = run_dir / "status.json"
    if not status_path.exists():
        raise ValueError("WSP run directory has no status.json; the run is incomplete")
    status = _read_json(status_path)
    if status.get("condition") != WSP_HARNESS_CONDITION[condition]:
        raise ValueError(
            "run directory is {!r}, not {!r}".format(
                status.get("condition"), WSP_HARNESS_CONDITION[condition]
            )
        )
    wsp: Dict[str, Any] = {
        "run_dir": str(run_dir),
        "run_id": status.get("run_id"),
        "status": status.get("status"),
    }
    for key in ("cost_usd", "input_tokens", "output_tokens", "runtime_seconds",
                "passes_used", "turns_used", "traces_used", "selected_candidate_index", "error"):
        if key in status:
            wsp[key] = status[key]
    run_record_path = run_dir / "run_record.json"
    if run_record_path.exists():
        record = _read_json(run_record_path)
        for key in ("cost_usd", "input_tokens", "output_tokens", "runtime_seconds",
                    "editing_provider", "editing_model"):
            if record.get(key) is not None:
                wsp[key] = record[key]
        if condition != "wsp_one_shot_scratch" and record.get("source_checkpoint_id") not in (None, baseline_hash):
            raise ValueError("WSP run record names a different source checkpoint")

    if status.get("status") == "complete":
        edited = run_dir / (
            "generated_checkpoint.pt"
            if condition == "wsp_one_shot_scratch"
            else "edited_checkpoint.pt"
        )
        _, metadata = load_checkpoint(edited)
        if condition == "wsp_one_shot_scratch":
            if metadata.get("condition") != "weight_generated":
                raise ValueError("scratch checkpoint lacks weight-generated provenance")
            if metadata.get("source_checkpoint_sha256") is not None:
                raise ValueError("scratch checkpoint unexpectedly names a source checkpoint")
        elif metadata.get("parent_checkpoint_sha256") != baseline_hash:
            raise ValueError("edited checkpoint does not descend from the given baseline")
        report_path = run_dir / WSP_EDIT_REPORT_FILES[condition]
        if report_path.exists():
            report = _read_json(report_path)
            for key in ("changed_parameter_count", "changed_parameter_fraction",
                        "generated_parameter_count", "max_absolute_value",
                        "max_absolute_delta", "mean_absolute_delta", "edit_sha256",
                        "program_sha256"):
                if key in report:
                    wsp[key] = report[key]
        resolved["checkpoint"] = edited
    elif status.get("status") == "failed":
        if condition == "wsp_one_shot_scratch":
            raise ValueError("failed scratch generation has no checkpoint to score")
        resolved["checkpoint"] = Path(baseline_checkpoint)
        resolved["edit_failed"] = True
    else:
        raise ValueError("unrecognized WSP status: {!r}".format(status.get("status")))
    resolved["wsp"] = wsp
    return resolved


def evaluate(
    *,
    output_dir: Path,
    dataset_dir: Path,
    splits: Sequence[str] = SEALED_TEST_SPLITS,
    condition: Optional[str] = None,
    reference: Optional[str] = None,
    checkpoint: Optional[Path] = None,
    wsp_run_dir: Optional[Path] = None,
    baseline_checkpoint: Optional[Path] = None,
    seed: Optional[int] = None,
    attempt: Optional[str] = None,
    threshold: float = DEFAULT_THRESHOLD,
    expected_dataset_sha256: Optional[str] = PROTOCOL_DATASET_MANIFEST_SHA256,
    batch_size: int = 256,
    command: Optional[str] = None,
) -> Dict[str, Any]:
    """Score one condition or reference baseline and write its result files."""

    if (condition is None) == (reference is None):
        raise ValueError("give exactly one of a model condition or a reference baseline")
    if reference is not None and reference not in REFERENCE_BASELINES:
        raise ValueError("unknown reference baseline: {!r}".format(reference))
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between zero and one")
    if not splits or len(set(splits)) != len(splits):
        raise ValueError("splits must be a non-empty list without duplicates")
    if condition is not None and seed is None:
        raise ValueError("model conditions require a seed")
    if condition in WSP_HARNESS_CONDITION and attempt is None:
        raise ValueError("WSP conditions require an attempt identifier")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(
            "{} already exists; each final checkpoint is scored once".format(output_dir)
        )

    dataset_hash = check_dataset(dataset_dir, expected_dataset_sha256)
    resolved: Dict[str, Any] = {}
    checkpoint_hash = None
    architecture = None
    if condition is not None:
        resolved = resolve_model_condition(
            condition,
            checkpoint=checkpoint,
            wsp_run_dir=wsp_run_dir,
            baseline_checkpoint=baseline_checkpoint,
        )
        checkpoint_hash = sha256_file(resolved["checkpoint"])

    
    split_examples = {split: load_evaluation_split(dataset_dir, split) for split in splits}

    all_rows: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {}
    for split, examples in split_examples.items():
        if condition is not None:
            logits, (model, metadata) = checkpoint_logits(
                resolved["checkpoint"], examples, batch_size
            )
            architecture = model.config.architecture
            source_dataset = metadata.get("dataset_manifest_sha256")
            if source_dataset is not None and source_dataset != dataset_hash:
                raise ValueError("checkpoint was trained against a different dataset")
            probabilities = [_sigmoid(value) for value in logits]
        else:
            logits = None
            probabilities = reference_probabilities(reference, examples)
        rows = build_prediction_rows(split, examples, probabilities, threshold, logits)
        all_rows.extend(rows)
        metrics[split] = split_metrics(rows)

    provenance = {
        "architecture": architecture,
        "attempt": attempt,
        "checkpoint_path": str(resolved["checkpoint"]) if resolved else None,
        "checkpoint_sha256": checkpoint_hash,
        "command": command,
        "condition": condition if condition is not None else "reference:" + reference,
        "dataset_dir": str(dataset_dir),
        "dataset_manifest_sha256": dataset_hash,
        "edit_failed": resolved.get("edit_failed", False),
        "evaluator_version": EVALUATOR_VERSION,
        "git_commit": _git_commit(Path(__file__).resolve().parent),
        "kind": "model" if condition is not None else "reference",
        "protocol_document": PROTOCOL_DOCUMENT,
        "seed": seed,
        "source_checkpoint_sha256": resolved.get("source_checkpoint_sha256"),
        "splits": list(splits),
        "threshold": threshold,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wsp": resolved.get("wsp"),
    }

    output_dir.mkdir(parents=True)
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(output_dir / "metrics.json", metrics)
    _write_json(output_dir / "provenance.json", provenance)
    return {"metrics": metrics, "provenance": provenance}


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import shlex
    import sys

    parser = argparse.ArgumentParser(
        description="Score one condition or reference baseline (docs/evaluation_protocol.md)."
    )
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--condition", choices=MODEL_CONDITIONS)
    who.add_argument("--reference", choices=REFERENCE_BASELINES)
    parser.add_argument("--checkpoint", type=Path, help="baseline or fine_tuned checkpoint")
    parser.add_argument("--wsp-run-dir", type=Path, help="dyck-wsp output directory")
    parser.add_argument(
        "--baseline-checkpoint", type=Path,
        help="the seed's shared baseline; required for every adapted condition",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--attempt", help="WSP attempt identifier, e.g. attempt01")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/master/v1"))
    parser.add_argument(
        "--splits", nargs="+", default=list(SEALED_TEST_SPLITS),
        choices=sorted(STAGE_FOR_SPLIT),
        help="defaults to the four sealed test splits; use 'validation' for dry runs",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--dataset-sha256", default=PROTOCOL_DATASET_MANIFEST_SHA256,
        help="expected manifest hash; 'any' skips the check (fixtures only)",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)

    try:
        result = evaluate(
            output_dir=args.output_dir,
            dataset_dir=args.dataset_dir,
            splits=args.splits,
            condition=args.condition,
            reference=args.reference,
            checkpoint=args.checkpoint,
            wsp_run_dir=args.wsp_run_dir,
            baseline_checkpoint=args.baseline_checkpoint,
            seed=args.seed,
            attempt=args.attempt,
            threshold=args.threshold,
            expected_dataset_sha256=None if args.dataset_sha256 == "any" else args.dataset_sha256,
            batch_size=args.batch_size,
            command=" ".join(shlex.quote(part) for part in ["evaluate"] + list(argv or sys.argv[1:])),
        )
    except (ValueError, PermissionError, FileExistsError) as error:
        parser.error(str(error))
    for split, values in result["metrics"].items():
        print(
            "{:<40} balanced_accuracy={}  closing_order_accuracy={}".format(
                split, values["balanced_accuracy"], values["closing_order_accuracy"]
            )
        )
    return 0

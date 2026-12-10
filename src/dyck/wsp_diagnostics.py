"""Adaptation-only diagnostics for weight-space programming harnesses."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

from .acceptor import batch_examples, load_acceptor_examples
from .io import verify_dataset_directory
from .lstm_acceptor import collate_acceptor_batch
from .vocabulary import decode_ids
from .weight_editing import load_checkpoint, sha256_file


def _rounded(value: float) -> float:
    return round(float(value), 8)


def _metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    positives = sum(row["label"] == 1 for row in rows)
    negatives = total - positives
    true_positive = sum(row["label"] == 1 and row["prediction"] == 1 for row in rows)
    true_negative = sum(row["label"] == 0 and row["prediction"] == 0 for row in rows)
    positive_recall = true_positive / positives if positives else None
    negative_recall = true_negative / negatives if negatives else None
    balanced = (
        (positive_recall + negative_recall) / 2
        if positive_recall is not None and negative_recall is not None
        else None
    )
    return {
        "accuracy": _rounded(sum(row["correct"] for row in rows) / total) if total else None,
        "balanced_accuracy": _rounded(balanced) if balanced is not None else None,
        "count": total,
        "negative_count": negatives,
        "negative_recall": _rounded(negative_recall) if negative_recall is not None else None,
        "positive_count": positives,
        "positive_recall": _rounded(positive_recall) if positive_recall is not None else None,
    }


def _group_metrics(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[key])].append(row)
    return {name: _metrics(grouped[name]) for name in sorted(grouped)}


def build_adaptation_diagnostics(
    checkpoint_path: Path,
    dataset_dir: Path,
    *,
    threshold: float = 0.5,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Evaluate exactly the adaptation split and return a deterministic report."""

    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be strictly between zero and one")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    audit = verify_dataset_directory(Path(dataset_dir))
    if not audit["passed"]:
        raise ValueError("dataset failed verification: {}".format("; ".join(audit["errors"])))
    manifest_path = Path(dataset_dir) / "manifest.json"
    dataset_hash = sha256_file(manifest_path)
    model, metadata = load_checkpoint(checkpoint_path)
    source_dataset_hash = metadata.get("dataset_manifest_sha256")
    if source_dataset_hash is not None and source_dataset_hash != dataset_hash:
        raise ValueError("checkpoint and dataset manifest hashes differ")
    examples = load_acceptor_examples(
        Path(dataset_dir) / "records.jsonl",
        split="adaptation",
        stage="weight_editing",
    )

    rows: List[Dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch in batch_examples(examples, batch_size):
            input_ids, lengths, labels = collate_acceptor_batch(batch)
            logits = model(input_ids, lengths)
            probabilities = torch.sigmoid(logits)
            for example, label, logit, probability in zip(
                batch, labels.tolist(), logits.tolist(), probabilities.tolist()
            ):
                prediction = int(probability >= threshold)
                rows.append(
                    {
                        "corruption_type": example.corruption_type,
                        "correct": bool(prediction == int(label)),
                        "example_id": example.example_id,
                        "label": int(label),
                        "length": example.length,
                        "logit": _rounded(logit),
                        "pair_id": example.pair_id,
                        "prediction": prediction,
                        "probability_valid": _rounded(probability),
                        "reference_depth": example.reference_depth,
                        "token_ids": list(example.token_ids),
                        "tokens": decode_ids(example.token_ids),
                    }
                )
    rows.sort(key=lambda row: row["example_id"])
    return {
        "architecture": model.config.architecture,
        "dataset_manifest_sha256": dataset_hash,
        "metrics": _metrics(rows),
        "metrics_by_corruption": _group_metrics(rows, "corruption_type"),
        "metrics_by_depth": _group_metrics(rows, "reference_depth"),
        "metrics_by_length": _group_metrics(rows, "length"),
        "predictions": rows,
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "split": "adaptation",
        "stage": "weight_editing",
        "threshold": threshold,
    }


def compare_diagnostics(
    source: Dict[str, Any], candidate: Dict[str, Any]
) -> Dict[str, Any]:
    """Describe adaptation changes between source and candidate reports."""

    source_rows = {row["example_id"]: row for row in source["predictions"]}
    candidate_rows = {row["example_id"]: row for row in candidate["predictions"]}
    if set(source_rows) != set(candidate_rows):
        raise ValueError("diagnostics do not contain the same adaptation examples")
    rescued = []
    regressed = []
    changed_predictions = []
    for example_id in sorted(source_rows):
        before = source_rows[example_id]
        after = candidate_rows[example_id]
        if before["prediction"] != after["prediction"]:
            changed_predictions.append(example_id)
        if not before["correct"] and after["correct"]:
            rescued.append(example_id)
        if before["correct"] and not after["correct"]:
            regressed.append(example_id)
    source_balanced = source["metrics"]["balanced_accuracy"]
    candidate_balanced = candidate["metrics"]["balanced_accuracy"]
    return {
        "balanced_accuracy_delta": _rounded(candidate_balanced - source_balanced),
        "candidate_metrics": candidate["metrics"],
        "changed_prediction_ids": changed_predictions,
        "regressed_ids": regressed,
        "rescued_ids": rescued,
        "source_metrics": source["metrics"],
    }


def closing_order_margins(diagnostics: dict) -> dict:
    """Summarize how well valid strings outrank matched closing-order swaps."""

    rows = diagnostics["predictions"]
    valid = {row["pair_id"]: row for row in rows if row["label"] == 1}
    pairs = []
    for row in rows:
        if row["corruption_type"] != "closing_order":
            continue
        positive = valid[row["pair_id"]]
        pairs.append({
            "negative_example_id": row["example_id"],
            "valid_logit": positive["logit"],
            "invalid_logit": row["logit"],
            "margin": _rounded(positive["logit"] - row["logit"]),
        })
    pairs.sort(key=lambda pair: (pair["margin"], pair["negative_example_id"]))
    margins = [pair["margin"] for pair in pairs]
    return {
        "pairs": len(margins),
        "pairs_ranked_correctly": sum(margin > 0 for margin in margins),
        "mean_margin": _rounded(sum(margins) / len(margins)) if margins else None,
        "worst_pairs": pairs[:5],
    }

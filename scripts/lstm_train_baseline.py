"""Train and save a reproducible shared LSTM baseline on base_train only."""

import argparse
import json
import math
import random
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from dyck.acceptor import batch_examples, load_acceptor_examples
from dyck.io import verify_dataset_directory
from dyck.lstm_acceptor import LSTMAcceptor, collate_acceptor_batch
from dyck.weight_editing import save_checkpoint, sha256_file


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _training_metrics(model, examples, batch_size):
    labels = []
    predictions = []
    model.eval()
    with torch.no_grad():
        for batch in batch_examples(examples, batch_size):
            input_ids, lengths, batch_labels = collate_acceptor_batch(batch)
            batch_predictions = (torch.sigmoid(model(input_ids, lengths)) >= 0.5).long()
            labels.extend(int(value) for value in batch_labels.tolist())
            predictions.extend(int(value) for value in batch_predictions.tolist())
    positive = sum(label == 1 for label in labels)
    negative = len(labels) - positive
    positive_recall = sum(
        label == 1 and prediction == 1
        for label, prediction in zip(labels, predictions)
    ) / positive
    negative_recall = sum(
        label == 0 and prediction == 0
        for label, prediction in zip(labels, predictions)
    ) / negative
    return {
        "accuracy": sum(
            label == prediction for label, prediction in zip(labels, predictions)
        )
        / len(labels),
        "balanced_accuracy": (positive_recall + negative_recall) / 2,
        "negative_recall": negative_recall,
        "positive_recall": positive_recall,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/master/v1"))
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists")
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("epochs and batch size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")

    audit = verify_dataset_directory(args.dataset_dir)
    if not audit["passed"]:
        parser.error("dataset failed verification: " + "; ".join(audit["errors"]))
    dataset_hash = sha256_file(args.dataset_dir / "manifest.json")
    examples = load_acceptor_examples(
        args.dataset_dir / "records.jsonl",
        split="base_train",
        stage="initial_training",
    )
    positive_count = sum(example.label for example in examples)
    negative_count = len(examples) - positive_count
    positive_weight = negative_count / positive_count

    random_generator = random.Random(args.seed)
    torch.manual_seed(args.seed)
    model = LSTMAcceptor()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight])
    )

    started = time.monotonic()
    history = []
    for epoch in range(1, args.epochs + 1):
        random_generator.shuffle(examples)
        model.train()
        total_loss = 0.0
        for batch in batch_examples(examples, args.batch_size):
            input_ids, lengths, labels = collate_acceptor_batch(batch)
            optimizer.zero_grad()
            loss = loss_function(model(input_ids, lengths), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)
        history.append({"epoch": epoch, "mean_training_loss": total_loss / len(examples)})
    runtime_seconds = time.monotonic() - started

    configuration = {
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "loss": "BCEWithLogitsLoss",
        "optimizer": "Adam",
        "positive_class_weight": positive_weight,
        "seed": args.seed,
    }
    metadata = {
        **configuration,
        "condition": "baseline",
        "dataset_manifest_sha256": dataset_hash,
        "stage": "initial_training",
        "visible_splits": ["base_train"],
    }
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "baseline.pt"
    manifest = save_checkpoint(checkpoint_path, model, metadata)
    log = {
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "command": " ".join(shlex.quote(part) for part in sys.argv),
        "configuration": configuration,
        "dataset_manifest_sha256": dataset_hash,
        "git_commit": _git_commit(),
        "history": history,
        "parameter_count": manifest["parameter_count"],
        "runtime_seconds": runtime_seconds,
        "training_class_counts": {
            "invalid": negative_count,
            "valid": positive_count,
        },
        "training_metrics": _training_metrics(model, examples, args.batch_size),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.output_dir / "training_log.json").write_text(
        json.dumps(log, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(log, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

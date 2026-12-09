"""Train the gradient-based adaptation baseline from a shared LSTM checkpoint."""

import argparse
import json
import math
import random
from pathlib import Path

import torch

from dyck.acceptor import batch_examples, load_acceptor_examples
from dyck.io import verify_dataset_directory
from dyck.lstm_acceptor import LSTMAcceptor, collate_acceptor_batch
from dyck.weight_editing import load_checkpoint, save_checkpoint, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for run artifacts")
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/master/v1"))
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if args.output_dir.exists():
        parser.error("output directory already exists")

    audit = verify_dataset_directory(args.dataset_dir)
    if not audit["passed"]:
        parser.error("dataset failed verification: " + "; ".join(audit["errors"]))
    dataset_hash = sha256_file(args.dataset_dir / "manifest.json")
    source_hash = sha256_file(args.checkpoint)
    torch.manual_seed(args.seed)
    model, source_metadata = load_checkpoint(args.checkpoint)
    if not isinstance(model, LSTMAcceptor):
        parser.error("source checkpoint must contain an LSTM acceptor")
    source_dataset_hash = source_metadata.get("dataset_manifest_sha256")
    if source_dataset_hash is not None and source_dataset_hash != dataset_hash:
        parser.error("source checkpoint and adaptation dataset manifest hashes differ")

    examples = load_acceptor_examples(
        args.dataset_dir / "records.jsonl", split="adaptation", stage="fine_tuning"
    )
    positives = sum(example.label for example in examples)
    negatives = len(examples) - positives
    if not positives or not negatives:
        parser.error("adaptation requires examples of both classes")
    positive_weight = negatives / positives
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([positive_weight]))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    rng = random.Random(args.seed)
    history = []
    model.train()
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(examples)
        total_loss = 0.0
        for batch in batch_examples(examples, args.batch_size):
            inputs, lengths, labels = collate_acceptor_batch(batch)
            optimizer.zero_grad()
            loss = criterion(model(inputs, lengths), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)
        history.append({"epoch": epoch, "mean_training_loss": total_loss / len(examples)})

    metadata = {
        "condition": "fine_tuned",
        "stage": "fine_tuning",
        "visible_splits": ["adaptation"],
        "seed": args.seed,
        "source_checkpoint_sha256": source_hash,
        "dataset_manifest_sha256": dataset_hash,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "loss": "BCEWithLogitsLoss",
        "positive_class_weight": positive_weight,
    }
    args.output_dir.mkdir(parents=True)
    manifest = save_checkpoint(args.output_dir / "fine_tuned.pt", model, metadata)
    log = {
        **metadata,
        "output_checkpoint_sha256": manifest["checkpoint_sha256"],
        "adaptation_class_counts": {"valid": positives, "invalid": negatives},
        "history": history,
    }
    (args.output_dir / "training_log.json").write_text(
        json.dumps(log, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()

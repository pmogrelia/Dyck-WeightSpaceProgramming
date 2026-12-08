"""Non-final pilot proving the paper-inspired LSTM can learn this dataset."""

import argparse
import json
import random
from pathlib import Path

import torch

from dyck.acceptor import load_acceptor_examples
from dyck.lstm_acceptor import LSTMAcceptor, collate_acceptor_batch


def score(model, examples):
    model.eval()
    input_ids, lengths, labels = collate_acceptor_batch(examples)
    with torch.no_grad():
        predictions = (torch.sigmoid(model(input_ids, lengths)) >= 0.5).float()
    positive = labels == 1
    negative = labels == 0
    positive_recall = float((predictions[positive] == 1).float().mean().item())
    negative_recall = float((predictions[negative] == 0).float().mean().item())
    return {
        "accuracy": float((predictions == labels).float().mean().item()),
        "balanced_accuracy": (positive_recall + negative_recall) / 2,
        "negative_recall": negative_recall,
        "positive_recall": positive_recall,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records", type=Path, default=Path("data/master/v1/records.jsonl")
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=167)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train = load_acceptor_examples(
        args.records, split="base_train", stage="initial_training"
    )
    validation = load_acceptor_examples(
        args.records, split="validation", stage="model_selection"
    )
    model = LSTMAcceptor()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    positive_count = sum(example.label for example in train)
    negative_count = len(train) - positive_count
    loss_function = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negative_count / positive_count])
    )

    for _ in range(args.epochs):
        random.shuffle(train)
        model.train()
        for start in range(0, len(train), args.batch_size):
            batch = train[start : start + args.batch_size]
            input_ids, lengths, labels = collate_acceptor_batch(batch)
            optimizer.zero_grad()
            loss = loss_function(model(input_ids, lengths), labels)
            loss.backward()
            optimizer.step()

    result = {
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "seed": args.seed,
        "training_class_counts": {
            "negative": negative_count,
            "positive": positive_count,
        },
        "training_metrics": score(model, train),
        "validation_metrics": score(model, validation),
        "warning": "Smoke-test evidence only; this is not the final baseline run.",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

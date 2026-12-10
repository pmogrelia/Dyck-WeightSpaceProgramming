"""Fit one classifier-bias offset using only the adaptation split."""

import argparse
from pathlib import Path

import torch

from dyck.weight_editing import load_checkpoint, save_checkpoint
from dyck.wsp_diagnostics import build_adaptation_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/master/v1"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output checkpoint already exists")
    diagnostics = build_adaptation_diagnostics(args.baseline, args.dataset_dir)
    rows = diagnostics["predictions"]
    logits = torch.tensor([row["logit"] for row in rows], dtype=torch.float64)
    labels = torch.tensor([bool(row["label"]) for row in rows])
    # Search -8 to +8 in increments of 0.01. Break ties toward zero, then lower.
    offsets = torch.arange(-800, 801, dtype=torch.float64) / 100
    predictions = logits[None, :] + offsets[:, None] >= 0
    scores = predictions[:, labels].sum(1) * (~labels).sum()
    scores += (~predictions[:, ~labels]).sum(1) * labels.sum()
    best = min(range(len(offsets)), key=lambda i: (-scores[i].item(), abs(i - 800), i))
    offset = offsets[best].item()
    model, metadata = load_checkpoint(args.baseline)
    with torch.no_grad():
        model.classifier.bias.add_(offset)
    save_checkpoint(args.output, model, {
        **metadata, "condition": "bias_only", "bias_offset": offset,
        "source_checkpoint_sha256": diagnostics["source_checkpoint_sha256"],
        "dataset_manifest_sha256": diagnostics["dataset_manifest_sha256"],
        "visible_splits": ["adaptation"],
    })
    print(f"Fitted bias offset: {offset:+.2f}")


if __name__ == "__main__":
    main()

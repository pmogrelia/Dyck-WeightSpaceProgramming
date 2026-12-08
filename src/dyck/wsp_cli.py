"""Command-line tools for the Track 2/Track 3 model handoff."""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .weight_editing import apply_sparse_edit, export_weight_snapshot, load_checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect, export, or edit an acceptor checkpoint")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="validate a checkpoint")
    inspect_parser.add_argument("checkpoint", type=Path)

    export_parser = subparsers.add_parser("export", help="export weights to JSON")
    export_parser.add_argument("checkpoint", type=Path)
    export_parser.add_argument("output", type=Path)

    apply_parser = subparsers.add_parser("apply", help="validate and apply a sparse edit")
    apply_parser.add_argument("checkpoint", type=Path)
    apply_parser.add_argument("edit", type=Path)
    apply_parser.add_argument("output", type=Path)
    apply_parser.add_argument("--max-changed-fraction", type=float, default=1.0)
    apply_parser.add_argument("--max-abs-value", type=float, default=100.0)
    apply_parser.add_argument("--allow-parameter", action="append", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        model, metadata = load_checkpoint(args.checkpoint)
        result = {
            "architecture": model.config.architecture,
            "metadata": metadata,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        }
    elif args.command == "export":
        result = export_weight_snapshot(args.checkpoint, args.output)
    else:
        result = apply_sparse_edit(
            args.checkpoint,
            args.edit,
            args.output,
            allowed_parameters=args.allow_parameter,
            max_changed_fraction=args.max_changed_fraction,
            max_abs_value=args.max_abs_value,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

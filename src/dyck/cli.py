"""Command-line entry point for reproducible dataset generation."""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .dataset_schema import GenerationConfig, SplitConfig
from .generation import generate_records
from .io import write_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=167)
    parser.add_argument("--valid-count", type=int, default=100)
    parser.add_argument("--valid-per-stratum", type=int)
    parser.add_argument("--invalid-per-corruption", type=int, default=1)
    parser.add_argument(
        "--corruption-types", nargs="+", default=["closing_order"]
    )
    parser.add_argument("--min-length", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=16)
    parser.add_argument("--min-depth", type=int, default=1)
    parser.add_argument("--max-depth", type=int, default=8)
    parser.add_argument("--include-eos", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=100000)
    parser.add_argument("--train-max-depth", type=int, default=4)
    parser.add_argument("--train-max-length", type=int, default=16)
    parser.add_argument("--depth-ood-min", type=int, default=5)
    parser.add_argument("--depth-ood-max", type=int, default=8)
    parser.add_argument("--length-ood-min", type=int, default=18)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config:
        config = GenerationConfig.from_dict(json.loads(args.config.read_text()))
    else:
        split = SplitConfig(
            train_max_depth=args.train_max_depth,
            train_max_length=args.train_max_length,
            depth_ood_min=args.depth_ood_min,
            depth_ood_max=args.depth_ood_max,
            length_ood_min=args.length_ood_min,
        )
        config = GenerationConfig(
            seed=args.seed,
            valid_count=args.valid_count,
            valid_per_stratum=args.valid_per_stratum,
            invalid_per_corruption=args.invalid_per_corruption,
            min_length=args.min_length,
            max_length=args.max_length,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            include_eos=args.include_eos,
            corruption_types=tuple(args.corruption_types),
            max_attempts=args.max_attempts,
            split=split,
        )
    records, stats = generate_records(config)
    manifest = write_dataset(args.output_dir, config, records, stats)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

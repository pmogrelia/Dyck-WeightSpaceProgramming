"""Command-line tools for inspecting and editing LSTM weights."""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .weight_editing import apply_sparse_edit, export_weight_snapshot, load_checkpoint
from .wsp_diagnostics import build_adaptation_diagnostics
from .wsp_harness import HarnessSettings, run_one_shot, run_tool_assisted
from .wsp_provider import OpenAICompatibleClient, ResponsesClient, StaticResponseClient, XAIResponsesClient


def _add_harness_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/master/v1"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--provider", choices=("static", "openai-compatible", "xai-responses-stream", "openai-responses-stream"),
        required=True,
    )
    parser.add_argument("--model", default="static-response")
    parser.add_argument("--response-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-changed-fraction", type=float, default=0.25)
    parser.add_argument("--max-abs-value", type=float, default=100.0)
    parser.add_argument("--allow-parameter", action="append", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--input-cost-per-million", type=float)
    parser.add_argument("--output-cost-per-million", type=float)
    parser.add_argument("--max-total-input-tokens", type=int)
    parser.add_argument("--max-total-output-tokens", type=int)
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--max-runtime-seconds", type=float)


def _client_from_args(args):
    if args.provider == "static":
        if args.response_file is None:
            raise ValueError("--response-file is required for the static provider")
        return StaticResponseClient.from_file(args.response_file, model_name=args.model)
    openai = args.provider == "openai-responses-stream"
    streaming = openai or args.provider == "xai-responses-stream"
    client_type = (
        ResponsesClient if openai else XAIResponsesClient if streaming else OpenAICompatibleClient
    )
    return client_type(
        base_url=args.base_url or ("https://api.openai.com/v1" if openai else "https://api.x.ai/v1"),
        api_key_env=args.api_key_env or ("OPENAI_API_KEY" if openai else "XAI_API_KEY"),
        model_name=args.model,
        temperature=args.temperature if args.temperature is not None or openai else 0.0,
        max_output_tokens=args.max_output_tokens,
        reasoning_effort=args.reasoning_effort,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        **({"stream": True} if streaming else {}),
    )


def _settings_from_args(args) -> HarnessSettings:
    return HarnessSettings(
        run_id=args.run_id,
        max_changed_fraction=args.max_changed_fraction,
        max_abs_value=args.max_abs_value,
        allowed_parameters=args.allow_parameter,
        threshold=args.threshold,
        input_cost_per_million=args.input_cost_per_million,
        output_cost_per_million=args.output_cost_per_million,
        max_total_input_tokens=args.max_total_input_tokens,
        max_total_output_tokens=args.max_total_output_tokens,
        max_cost_usd=args.max_cost_usd,
        max_runtime_seconds=args.max_runtime_seconds,
    )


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

    diagnose_parser = subparsers.add_parser(
        "diagnose", help="build adaptation-only model diagnostics"
    )
    diagnose_parser.add_argument("checkpoint", type=Path)
    diagnose_parser.add_argument("output", type=Path)
    diagnose_parser.add_argument("--dataset-dir", type=Path, default=Path("data/master/v1"))
    diagnose_parser.add_argument("--threshold", type=float, default=0.5)

    one_shot_parser = subparsers.add_parser(
        "one-shot", help="run one no-feedback weight-editing attempt"
    )
    _add_harness_arguments(one_shot_parser)

    for command in ("tool-assisted", "tool-assisted-v3"):
        tool_parser = subparsers.add_parser(command)
        _add_harness_arguments(tool_parser)
        tool_parser.add_argument("--max-passes", type=int, default=4 if command.endswith("-v3") else 10)
        tool_parser.add_argument("--max-turns", type=int, default=40)
        tool_parser.add_argument("--max-inspections", type=int, default=20)
        tool_parser.add_argument("--resume", action="store_true")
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
    elif args.command == "apply":
        result = apply_sparse_edit(
            args.checkpoint,
            args.edit,
            args.output,
            allowed_parameters=args.allow_parameter,
            max_changed_fraction=args.max_changed_fraction,
            max_abs_value=args.max_abs_value,
        )
    elif args.command == "diagnose":
        result = build_adaptation_diagnostics(
            args.checkpoint, args.dataset_dir, threshold=args.threshold
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result = {
            "output": str(args.output),
            "source_checkpoint_sha256": result["source_checkpoint_sha256"],
            "metrics": result["metrics"],
        }
    elif args.command == "one-shot":
        try:
            client = _client_from_args(args)
        except ValueError as error:
            parser.error(str(error))
        result = run_one_shot(
            args.checkpoint,
            args.dataset_dir,
            args.output_dir,
            client,
            _settings_from_args(args),
        )
    else:
        try:
            client = _client_from_args(args)
        except ValueError as error:
            parser.error(str(error))
        result = run_tool_assisted(
            args.checkpoint,
            args.dataset_dir,
            args.output_dir,
            client,
            _settings_from_args(args),
            max_passes=args.max_passes,
            max_turns=args.max_turns,
            max_inspections=args.max_inspections,
            max_traces=4 if args.command == "tool-assisted-v3" else 0,
            require_full_budget=args.command == "tool-assisted-v3",
            resume=args.resume,
        )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

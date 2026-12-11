"""CLI for the independent one-shot from-scratch WSP harness."""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from .wsp_provider import OpenAICompatibleClient, StaticResponseClient, XAIResponsesClient
from .wsp_scratch_harness import (
    RAW_BRACKET_SCRATCH_PROMPT,
    SCRATCH_PROMPT_VERSIONS,
    ScratchHarnessSettings,
    run_scratch_one_shot,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate every LSTM acceptor weight from scratch in one provider response"
    )
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/master/v1"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", type=int, default=167)
    parser.add_argument(
        "--provider",
        choices=("static", "openai-compatible", "xai-responses", "xai-responses-stream"),
        required=True,
    )
    parser.add_argument("--model", default="static-response")
    parser.add_argument("--response-file", type=Path)
    parser.add_argument("--base-url", default="https://api.x.ai/v1")
    parser.add_argument("--api-key-env", default="XAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=32768)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-abs-value", type=float, default=100.0)
    parser.add_argument("--input-cost-per-million", type=float)
    parser.add_argument("--output-cost-per-million", type=float)
    parser.add_argument("--max-total-input-tokens", type=int)
    parser.add_argument("--max-total-output-tokens", type=int)
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--max-runtime-seconds", type=float)
    parser.add_argument("--zero-default", action="store_true",
                        help="use the zero-default scratch program format")
    parser.add_argument(
        "--prompt-version", choices=SCRATCH_PROMPT_VERSIONS, default=RAW_BRACKET_SCRATCH_PROMPT
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.provider == "static":
        if args.response_file is None:
            parser.error("--response-file is required for the static provider")
        client = StaticResponseClient.from_file(args.response_file, model_name=args.model)
    else:
        responses = args.provider in {"xai-responses", "xai-responses-stream"}
        client_type = XAIResponsesClient if responses else OpenAICompatibleClient
        client = client_type(
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            model_name=args.model,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            reasoning_effort=args.reasoning_effort,
            timeout_seconds=args.timeout_seconds,
            max_retries=args.max_retries,
            **({"stream": True} if args.provider == "xai-responses-stream" else {}),
        )
    result = run_scratch_one_shot(
        args.dataset_dir,
        args.output_dir,
        client,
        ScratchHarnessSettings(
            run_id=args.run_id,
            seed=args.seed,
            max_abs_value=args.max_abs_value,
            input_cost_per_million=args.input_cost_per_million,
            output_cost_per_million=args.output_cost_per_million,
            max_total_input_tokens=args.max_total_input_tokens,
            max_total_output_tokens=args.max_total_output_tokens,
            max_cost_usd=args.max_cost_usd,
            max_runtime_seconds=args.max_runtime_seconds,
            zero_default=args.zero_default,
            prompt_version=args.prompt_version,
        ),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

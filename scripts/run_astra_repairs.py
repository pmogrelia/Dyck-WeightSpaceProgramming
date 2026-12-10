"""Run seed-167 Astra one-shot and original tool-assisted repair."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dyck.evaluation import evaluate
from dyck.wsp_harness import HarnessSettings, run_one_shot, run_tool_assisted
from dyck.wsp_provider import ResponsesClient

CONDITIONS = {
    "one_shot": "wsp_one_shot",
    "tool_assisted": "wsp_tool_assisted",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/wsp/astra_repairs"))
    parser.add_argument("--evaluate-only", action="store_true", help="score existing completed attempts")
    args = parser.parse_args()
    if not args.evaluate_only and not os.environ.get("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY in the local environment before running Astra")
    output_dir = args.output_dir
    if not args.evaluate_only and output_dir.exists():
        parser.error("Use a new output directory so previous attempts are preserved")
    baseline = Path("artifacts/baseline/seed167/baseline.pt")
    dataset = Path("data/master/v1")
    if not baseline.is_file() or not (dataset / "manifest.json").is_file():
        parser.error("The seed-167 checkpoint and V1 dataset must exist")

    def repair(mode):
        run = output_dir / mode
        client = ResponsesClient(
            base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY",
            model_name="gpt-6-astra", max_output_tokens=4096, reasoning_effort="high",
            timeout_seconds=300, max_retries=0, stream=True,
        )
        one_shot = mode == "one_shot"
        settings = HarnessSettings(
            run_id=f"gpt6-astra-seed167-{mode}-attempt01",
            input_cost_per_million=10, output_cost_per_million=50,
            max_cost_usd=3 if one_shot else 30,
            max_total_input_tokens=200_000 if one_shot else 2_500_000,
            max_total_output_tokens=4096 if one_shot else 100_000,
            max_runtime_seconds=300 if one_shot else 1800,
        )
        try:
            if one_shot:
                result = run_one_shot(baseline, dataset, run, client, settings)
            else:
                result = run_tool_assisted(baseline, dataset, run, client, settings)
            return mode, result
        except Exception as error:
            return mode, {"status": "failed", "error": str(error)}

    attempts_path = output_dir / "attempts.json"
    if args.evaluate_only:
        results = json.loads(attempts_path.read_text(encoding="utf-8"))
    else:
        output_dir.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=len(CONDITIONS)) as pool:
            results = dict(pool.map(repair, CONDITIONS))
        attempts_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    for mode, result in results.items():
        evaluation_dir = output_dir / "evaluation" / mode
        if result["status"] == "complete" and not (evaluation_dir / "provenance.json").is_file():
            evaluate(
                output_dir=evaluation_dir, dataset_dir=dataset,
                condition=CONDITIONS[mode], wsp_run_dir=output_dir / mode,
                baseline_checkpoint=baseline, seed=167, attempt="attempt01",
            )
    return 0 if all(item["status"] == "complete" for item in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

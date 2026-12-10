# From-Scratch One-Shot Harness

This harness tests whether an editing LLM can directly write all 2,163 weights
of the fixed LSTM acceptor in one response. It is deliberately separate from
the repair harness: the command has no checkpoint argument and exposes no
trained weights, model predictions, dataset examples, gradients, tools,
execution feedback, validation data, or test data.

The prompt supplies only the Dyck-2 task, token IDs, LSTM equations, exact
architecture, tensor names, and tensor shapes. A successful response must
contain every tensor as explicit finite numbers in `dense-weight-program-v1`
format. The harness validates the complete state dictionary before creating
`generated_checkpoint.pt` and records that it has no source checkpoint.

## Live run

Keep `XAI_API_KEY` in a local `.env` file and load it into the shell without
committing it. Dense generation needs a larger output allowance than sparse
repair because all parameters must appear in the single response.

```bash
dyck-wsp-scratch \
  artifacts/wsp/scratch_one_shot/grok47_seed167_attempt01 \
  --dataset-dir data/master/v1 \
  --run-id grok47-scratch-seed167-attempt01 \
  --seed 167 \
  --provider xai-responses \
  --model grok-4.7 \
  --temperature 0 \
  --reasoning-effort high \
  --max-output-tokens 32768 \
  --input-cost-per-million 2 \
  --output-cost-per-million 6 \
  --max-total-output-tokens 32768 \
  --max-cost-usd 1 \
  --max-runtime-seconds 600
```

The output directory preserves the prompt, raw provider response, dense
program, generated checkpoint and manifest, validation report, cost and token
metadata, status, and run record. Failed paid attempts are preserved rather
than overwritten.

## Evaluation condition

Evaluate a successful run as `wsp_one_shot_scratch`. Unlike repair and
fine-tuning, this condition must not receive `--baseline-checkpoint` because it
does not descend from the trained baseline.

```bash
PYTHONPATH=src python3 scripts/evaluate.py \
  --condition wsp_one_shot_scratch \
  --wsp-run-dir artifacts/wsp/scratch_one_shot/grok47_seed167_attempt01 \
  --seed 167 \
  --attempt attempt01 \
  --output-dir artifacts/evaluation/test/wsp_one_shot_scratch_grok47_seed167_attempt01
```

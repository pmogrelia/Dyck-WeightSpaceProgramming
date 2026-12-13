# From-Scratch One-Shot Harness

This harness tests whether an editing LLM can directly write all 2,163 weights
of the fixed LSTM acceptor in one response. It is deliberately separate from
the repair harness: the command has no checkpoint argument and exposes no
trained weights, model predictions, dataset examples, gradients, tools,
execution feedback, validation data, or test data.

The prompt supplies only the Dyck-2 task, token IDs, LSTM behavior, exact
architecture, tensor names, and tensor shapes. The original
`dense-weight-program-v1` format lists each scalar explicitly. With
`--zero-default`, the editor instead declares zero as the default and
provides indexed nonzero values for each named tensor in
`zero-default-weight-program-v1`. Both formats construct the complete
state dictionary before saving `generated_checkpoint.pt`.

The default prompt, `raw-brackets-v2`, describes the evaluator's inputs.
Each sequence contains only brackets, and the classifier reads the hidden
state after the final bracket. The archived `framed-v1` prompt described
start and end tokens. Select it with `--prompt-version framed-v1` to
reproduce the original request. Each new run records the selected version
in `configuration.json` and saves the full text in `prompt.txt`.

## Replay the paper checkpoints

The [offline replay](README.md#reproduce-the-paper-results) reconstructs all
three scored scratch checkpoints. The [results bundle](results/final_comparison/README.md)
contains both prompt versions and the corrected Astra weight program. The
original [Grok program](results/grok47_scratch_seed167/weight_program.json)
and [Astra program](results/scratch_followups/astra_weight_program.json) are
archived alongside their original results.

## Live run

Keep `XAI_API_KEY` in a local `.env` file and load it into the shell. Run
one attempt at a time. The streaming provider reports request and response
milestones, and `--max-retries 0` keeps each attempt to one API call.

```bash
dyck-wsp-scratch \
  artifacts/wsp/scratch_one_shot/grok47_seed167_attempt04 \
  --dataset-dir data/master/v1 \
  --run-id grok47-scratch-seed167-attempt04 \
  --seed 167 \
  --provider xai-responses-stream \
  --model grok-4.7 \
  --temperature 0 \
  --reasoning-effort low \
  --max-output-tokens 16000 \
  --timeout-seconds 300 \
  --max-retries 0 \
  --zero-default \
  --prompt-version framed-v1 \
  --input-cost-per-million 2 \
  --output-cost-per-million 6 \
  --max-total-input-tokens 10000 \
  --max-total-output-tokens 150000 \
  --max-cost-usd 1.25 \
  --max-runtime-seconds 1200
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
  --wsp-run-dir artifacts/wsp/scratch_one_shot/grok47_seed167_attempt04 \
  --seed 167 \
  --attempt attempt04 \
  --output-dir artifacts/evaluation/test/wsp_one_shot_scratch_grok47_seed167_attempt04
```

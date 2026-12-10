# Weight-Repair Harness Guide

This guide covers checkpoint repair only. The independent one-shot protocol
that generates every weight without a source checkpoint is documented in
[SCRATCH_HARNESS_GUIDE.md](SCRATCH_HARNESS_GUIDE.md).

Track 3 has two implemented conditions. Both start from the same trained LSTM
checkpoint, expose only the frozen `adaptation` split, validate all proposed
weight changes, and save enough provenance to reconstruct the run.

The harness accepts only the repository's shared `LSTMAcceptor`, the same model
loaded by `scripts/lstm_fine_tune.py`. Give both conditions the exact same
baseline checkpoint path; neither condition should start from the other's
output. Their recorded source SHA-256 hashes must match.

## Conditions

**One-shot WSP** gives the editing model the complete architecture, weights,
Dyck-2 task description, and source-model adaptation diagnostics in one prompt.
It accepts one response and provides no execution feedback.

**Tool-assisted WSP** starts with the same information, then permits structured
weight inspection, candidate submission, notes, and up to 10 explicitly counted
adaptation-only feedback passes. It does not expose Python, gradients, training,
validation data, sealed tests, or arbitrary file access.

## Before running paid attempts

Freeze these choices with the group and keep them unchanged within a reported
protocol version:

- exact provider and model identifier;
- number of independent attempts per source-model seed;
- temperature, reasoning effort, response-token limit, and retry policy;
- editable tensors, changed-parameter fraction, and maximum absolute value;
- input/output token prices and total token, cost, and time limits; and
- tool-assisted turn and inspection limits. The feedback limit is at most 10.

Every attempt must begin from the same Track 2 checkpoint for its seed. Never
choose or revise edits using validation or test results.

## Install and inspect

```bash
python3 -m pip install -e '.[model]'

dyck-wsp inspect artifacts/checkpoints/lstm_seed167_baseline.pt

dyck-wsp diagnose \
  artifacts/checkpoints/lstm_seed167_baseline.pt \
  artifacts/wsp/diagnostics_seed167.json \
  --dataset-dir data/master/v1
```

## Dry run without an API call

Use `--provider static --response-file <file>` to exercise either complete
workflow offline. A one-shot response file contains one
`sparse-weight-edit-v1` object. A tool-assisted response file contains a JSON
list of `wsp-action-v1` objects, normally ending in `finalize`.

```bash
dyck-wsp one-shot \
  artifacts/checkpoints/lstm_seed167_baseline.pt \
  artifacts/wsp/one_shot/dry_seed167 \
  --dataset-dir data/master/v1 \
  --run-id dry-seed167 \
  --provider static \
  --response-file path/to/one_shot_response.json

dyck-wsp tool-assisted \
  artifacts/checkpoints/lstm_seed167_baseline.pt \
  artifacts/wsp/tool_assisted/dry_seed167 \
  --dataset-dir data/master/v1 \
  --run-id dry-tool-seed167 \
  --provider static \
  --response-file path/to/tool_responses.json \
  --max-passes 10 --max-turns 40 --max-inspections 20
```

## Provider run

The live adapter uses an HTTPS OpenAI-compatible `/chat/completions` endpoint.
The default base URL is xAI and the default key variable is `XAI_API_KEY`.
Pass the frozen provider settings and budgets explicitly; do not commit keys.

```bash
dyck-wsp one-shot \
  artifacts/checkpoints/lstm_seed167_baseline.pt \
  artifacts/wsp/one_shot/seed167_attempt01 \
  --dataset-dir data/master/v1 \
  --run-id seed167-attempt01 \
  --provider openai-compatible --model MODEL_ID \
  --temperature 0 --max-output-tokens 4096 \
  --max-changed-fraction 0.25 --max-abs-value 100 \
  --input-cost-per-million INPUT_PRICE \
  --output-cost-per-million OUTPUT_PRICE \
  --max-total-input-tokens INPUT_CAP \
  --max-total-output-tokens OUTPUT_CAP \
  --max-cost-usd COST_CAP --max-runtime-seconds TIME_CAP
```

Use the same provider and budget flags with `tool-assisted`. If a tool-assisted
run is interrupted, rerun the identical command with `--resume`; the harness
checks the source checkpoint, dataset, and frozen configuration before
continuing.

For live Grok transport diagnostics, use `--provider xai-responses-stream
--max-retries 0`. The terminal trace reports each request, HTTP status, response
ID, stream milestones, and completion or failure. The run directory's
`tool_calls.jsonl` records which actions the harness accepted and how many
adaptation feedback passes were used.

### Tool-Assisted V3

Use `dyck-wsp tool-assisted-v3`. It requires four distinct matched-pair
traces on the source checkpoint before submission and four distinct candidate
evaluations before finalization. All parameters remain eligible. Feedback
includes balanced accuracy, valid recall, closing-order accuracy, and
matched-pair logit margins. Grok or Astra can finalize any evaluated
candidate by index. Score the checkpoint as `wsp_tool_assisted_v3`.

Fit the bias control with `python3 scripts/fit_bias_control.py BASELINE
OUTPUT` and score it as `bias_only` with the same baseline and dataset.

### GPT-6 Astra comparison

Set `OPENAI_API_KEY` in the local environment and run
`PYTHONPATH=src python3 scripts/run_astra_repairs.py` from the repository root.
It runs one-shot and Tool-Assisted V1 on seed 167 with
high reasoning effort and the same adaptation data and edit limits as Grok.
OpenAI controls temperature for GPT-6 Astra. Successful runs are scored on
the V1 test splits. Attempt records and evaluations are written under
`artifacts/wsp/astra_repairs/`.
Run V3 separately with `dyck-wsp tool-assisted-v3 --provider openai-responses-stream
--model gpt-6-astra` plus the checkpoint, run directory, and budget arguments.

## What to preserve for the paper

Keep the complete run directory, including configuration, initial diagnostics,
prompt, raw provider request/response or transcript, accepted and rejected
actions, candidate edits, final edit report, checkpoint manifests, status, and
run record. Failed attempts count toward reliability and cost summaries. No
paid experimental call has been made by the repository implementation itself.

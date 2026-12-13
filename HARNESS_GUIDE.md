# Checkpoint repair

Both editors started from the [same trained seed-167 LSTM](results/final_comparison/baseline/baseline.pt.manifest.json)
used by gradient fine-tuning. The repair harness provides the model contract,
raw weights, and diagnostics computed on `adaptation`. The harness validates
the proposed sparse edits and applies them to a copy of the source weights.
It checks the source hash, tensor names, indices, finite values, and edit
limits. Test examples are loaded by the evaluator after finalization.

| Mode | Editor interaction | Seed-167 outcome |
| --- | --- | --- |
| One-shot | One response with a sparse edit. | Both editors changed only the output bias. |
| Tool-assisted V1 | Weight inspection, candidates, and adaptation-only feedback. The default maximum is ten evaluations. | Each completed run used one evaluation and changed only the output bias. |
| Tool-assisted V3 | Four distinct source-pair traces and four distinct candidate evaluations are required before finalization. | Grok changed three classifier weights and Astra changed two. |

V3 feedback includes valid recall, balanced accuracy, closing-order rejection,
and matched-pair logit margins. Eligible parameters include the recurrent
weights. The completed V3 edits changed only the final classifier.

## Reproduce the published repairs

Run [the offline replay](README.md#reproduce-the-paper-results) to apply the
[six finalized sparse edits](results/final_comparison/repair_edits/) and
evaluate their checkpoints. The [replay manifest](results/final_comparison/replay_manifest.json)
records the original editor, edit hash, available resource usage, and paths
for the archived artifacts. This reproduces the final edits and test scores.
Provider calls and intermediate candidate search are historical.

For a single edit, use:

```sh
dyck-wsp apply results/final_comparison/baseline/baseline.pt \
  results/final_comparison/repair_edits/grok-one-shot.json \
  artifacts/example/grok-one-shot.pt
```

To fit the bias-only comparison directly on the adaptation split:

```sh
python scripts/fit_bias_control.py results/final_comparison/baseline/baseline.pt \
  artifacts/example/bias-only.pt
```

The fit searches offsets from −8 to +8 in steps of 0.01 and chooses the
best adaptation balanced accuracy, breaking ties toward zero and then toward
the lower offset. The saved control used an offset of −0.49.

## Start a new provider run

The CLI subcommands are `dyck-wsp one-shot`, `dyck-wsp tool-assisted`, and
`dyck-wsp tool-assisted-v3`. Each has a `--help` page with the supported
provider, model, edit limits, and token, cost, and time budgets. For streaming,
use `xai-responses-stream` or `openai-responses-stream` with the corresponding
local environment variable `XAI_API_KEY` or `OPENAI_API_KEY`. Use a fresh run
directory. A saved tool-assisted run can be resumed with `--resume` and its
original settings.

For offline harness development, `--provider static --response-file PATH`
accepts a `sparse-weight-edit-v1` JSON object for one-shot, or a JSON list of
`wsp-action-v1` objects for tool-assisted sessions. Use
`dyck-wsp diagnose` to inspect adaptation diagnostics. Provider runs record
the configuration, status, edit report, final checkpoint, and charged-token
estimates when available. Tool-assisted runs also record actions and the
adaptation results shown to the editor.
[Attempt history](EXPERIMENT_STATUS.md) · [Scratch harness](SCRATCH_HARNESS_GUIDE.md)

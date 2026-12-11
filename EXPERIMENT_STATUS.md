# Experiment Status

Last updated: December 10, 2026

## Completed

### Shared LSTM baseline

- The fixed 2,163-parameter LSTM acceptor is trained for seeds 167, 168, and
  169. All adaptation methods use the same architecture and frozen dataset.
- Baseline validation and sealed-test evaluation are complete.

### Grok 4.7 one-shot repair — seed 167, attempt 02

- Status: complete.
- Protocol: Grok received the trained seed-167 baseline weights plus
  adaptation-only diagnostics, returned one sparse edit, and received no tools
  or feedback.
- Result: Grok changed one scalar, `classifier.bias[0]`, out of 2,163
  parameters. The harness allowed up to 25% of parameters, so the single-value
  edit was Grok's choice rather than a one-weight harness limit.
- Adaptation balanced accuracy increased from 99.54% to 100%.
- Validation and sealed-test evaluation are complete. Test changes versus the
  same seed-167 baseline are tiny and mixed: +0.16 percentage points balanced
  accuracy on depth generalization, +0.10 on length generalization, and -0.29
  on combined depth-and-length generalization. In-distribution performance is
  unchanged.
- The clean baseline-versus-repair tables and figures are in
  `results/grok47_repair_seed167/`.
- Provider usage: 40,436 input tokens, 158 output tokens, 70.9 seconds, and
  $0.08182.

### Grok 4.7 tool-assisted repair — seed 167

- Attempt 01 timed out before the first Chat Completions response. Attempt 02
  was interrupted locally while waiting for non-streaming Responses API headers.
- Attempt 03 completed through the streaming Responses API in 25 turns and
  used one adaptation feedback pass. It changed only `classifier.bias[0]`,
  setting it to −0.45 and fixing the sole adaptation error. Estimated cost for
  the completed run was $3.38 at the configured token rates.
- The repair made the same classifications as the one-shot edit on all four
  V1 test splits. Both used the same seed-167 baseline checkpoint.
- See `artifacts/wsp/tool_assisted/grok47_seed167_attempt03_transport.log`
  for HTTP and stream milestones, the run directory's `tool_calls.jsonl`
  for accepted and rejected actions, and
  `artifacts/evaluation/test_grok47_repair_comparison/` for tables and figures.

### Bias-only control — seed 167

- Fitting the bias on the adaptation split selected a −0.49 offset.
- On the V1 test benchmark, its predictions matched both Grok one-shot
  and Grok Tool-Assisted V1 on every example.

### GPT-6 Astra repair comparison — seed 167

- One-shot and Tool-Assisted V1 started from the same baseline used for Grok.
  Each changed only `classifier.bias[0]`. The tool-assisted run used one
  adaptation evaluation and finalized in three turns.
- Both matched the bias-only control, Grok one-shot, and Grok Tool-Assisted V1
  on every V1 test example.
- Run artifacts and evaluation tables and figures are in
  `artifacts/wsp/astra_repairs/`. Estimated total cost at the configured
  token rates for these two runs was $1.81.

### GPT-6 Astra Tool-Assisted V3 — seed 167

- Astra traced four distinct source pairs and evaluated four distinct
  candidates, then selected candidate 4 in 13 turns. All parameters were
  eligible. The selected edit changed two classifier weights and produced
  100% adaptation balanced accuracy. Estimated provider cost was $7.54.
- The adaptation mean matched closing-order logit margin rose from 21.87 to
  24.36. On the previously inspected V1 benchmark, the selected edit tied
  the fitted bias-only control in-distribution and was lower on all three
  generalization splits in balanced accuracy. This comparison covers one
  seed.
- See `artifacts/wsp/tool_assisted_v3/astra_seed167_attempt01/` for the
  trace actions and selected edit, and
  `artifacts/evaluation/test_astra_tool_assisted_v3_comparison/` for tables
  and figures.

### Grok 4.7 Tool-Assisted V3 — seed 167

- Grok used four distinct source traces and four candidate evaluations. It
  finalized candidate 3 in 13 turns, changing three classifier weights at
  indices 6, 7, and 9. Adaptation balanced accuracy reached 100%. Estimated
  provider cost was $2.45.
- On the V1 benchmark, it tied the bias-only control in-distribution and
  scored lower on all three generalization splits in balanced accuracy. It
  scored slightly higher than Astra V3 on depth and combined generalization
  and slightly lower on length.
- See `artifacts/wsp/tool_assisted_v3/grok47_seed167_attempt01/` for the run
  and `artifacts/evaluation/test_tool_assisted_v3_editor_comparison/` for
  the comparison tables and figures.

### Grok 4.7 repair extension — seeds 168 and 169

- Both seeds already had evaluated LSTM baselines. All repair attempts
  started from the corresponding original checkpoint.
- Seed 168 V3 completed at high reasoning. It changed two classifier
  weights and was below its baseline on all four V1 test splits.
- The other five high-reasoning runs exceeded a runtime or token limit.
  Both V1 modes and seed 169 V3 also exhausted their medium retry budgets
  before finalizing. Their saved candidates have no final test scores.
- Both medium one-shot runs returned usable edits but exceeded the
  output-token cap. Their saved responses were applied offline and scored
  separately as exploratory. The original failure records remain intact.
- The per-seed results and coverage are in
  `artifacts/evaluation/grok47_seeds167_169_repair_summary/coverage.md`.

### Grok 4.7 one-shot generation from scratch — seed 167

- The from-scratch harness is implemented separately from repair. It has no
  checkpoint argument and asks for all 2,163 values in one response.
- Attempt 01: failed after the original 10-minute client read timeout.
- Attempt 02: failed when xAI returned HTTP 500 after roughly 26 minutes.
- Attempt 03: switched to xAI's primary Responses endpoint, then was
  interrupted at the user's request before a response arrived.
- Attempt 04 completed as a single streamed request at low reasoning effort.
  Grok specified 269 indexed values and a zero default, which the harness
  expanded to a full 2,163-parameter LSTM. It received only the architecture
  and grammar task. There was no checkpoint or example data in the request.
- The generated model scored 100% balanced accuracy on validation and three
  sealed test splits and 99.80% on the combined depth-and-length split.
  It classified 1,748 of 1,750 test examples correctly. The run took about
  8 minutes 35 seconds and cost an estimated $0.30.
- See `artifacts/wsp/scratch_one_shot/grok47_seed167_attempt04/` for the
  program and checkpoint, and
  `artifacts/evaluation/test_grok47_scratch_seed167_comparison/` for the
  comparison with the trained seed-167 LSTM and its one-shot repair.

### Sequential scratch follow-ups — Grok and GPT-6 Astra

- Grok seed 168 streamed reasoning for about 26 minutes. The client closed
  the stream after it exceeded the 20-minute scoring limit. There was no
  complete weight program to score.
- Grok seed 169 finished in about 17 minutes 17 seconds. Its program assigned
  conflicting values to five recurrent weight positions and did not
  materialize a checkpoint.
- Astra seed 167 finished in about 2 minutes 28 seconds using the same
  architecture and zero-default format. It produced a valid checkpoint
  but predicted every test string invalid, for 50% balanced accuracy on
  each split. Estimated cost was $0.21.
- These were separate one-response attempts. The seed labels identify runs;
  the editor prompts contained the same architecture and no seed-specific
  checkpoint or data. No two requests were run concurrently.
- [Published follow-up results and graph](results/scratch_followups/README.md)

### GPT-6 Astra scratch rerun with raw brackets — seed 167

Astra generated a fresh checkpoint in one response using `raw-brackets-v2`.
The corrected prompt describes the raw bracket sequences the evaluator
actually sends. The original `framed-v1` prompt and its 50% scores are
preserved. The architecture, provider settings, and four V1 test splits
matched the original Astra run. This follow-up ran Astra only.

| Test split | Original balanced accuracy | Corrected balanced accuracy |
|---|---:|---:|
| In-distribution | 50.00% | 99.11% |
| Deeper nesting | 50.00% | 92.34% |
| Longer strings | 50.00% | 99.51% |
| Deeper and longer | 50.00% | 96.09% |

The new checkpoint classified 1,655 of 1,750 strings correctly and accepted
all 350 valid strings. Closing-order swaps remained the main weakness.
On the deeper-nesting split it rejected 38.75% of those swaps. The provider
run took 2 minutes 17 seconds at an estimated cost of $0.20.

- Generation and prompt: `artifacts/wsp/scratch_one_shot/astra_seed167_raw_brackets_attempt01/`
- Test metrics and predictions: `artifacts/evaluation/test/wsp_one_shot_scratch_astra_seed167_raw_brackets_attempt01/`

### Grok 4.7 scratch rerun with raw brackets — seed 167

One streamed attempt used the exact same corrected user prompt as Astra's
rerun. We closed the stream at the 20-minute budget while it was still
emitting reasoning events. There was no completed response or checkpoint
to evaluate. [Attempt record](results/final_comparison/grok_scratch_attempt.json)

### Matched gradient fine-tuning — seed 167

The original gradient fine-tuning artifact records a different source
checkpoint hash. We repeated the same five-epoch Adam recipe using the exact
original LSTM checkpoint used by the repair harnesses. It scored 100.00%,
82.66%, 97.46%, and 79.69% balanced accuracy on the four test splits.
[Comparison, checkpoints, and run provenance](results/final_comparison/README.md)

## Paper write-up

Use the final comparison for the seed-167 results and the per-seed repair
coverage table for the additional attempts. The failed and exploratory runs
remain in the attempt history.

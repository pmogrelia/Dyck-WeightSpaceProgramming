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

## Paused

### Grok 4.7 one-shot generation from scratch — seed 167

- The from-scratch harness is implemented separately from repair. It has no
  checkpoint argument and asks for all 2,163 values in one response.
- Attempt 01: failed after the original 10-minute client read timeout.
- Attempt 02: failed when xAI returned HTTP 500 after roughly 26 minutes.
- Attempt 03: switched to xAI's primary Responses endpoint, then was
  interrupted at the user's request before a response arrived.
- No scratch checkpoint exists yet, so scratch evaluation and comparison graphs
  remain pending.

## Remaining experiment work

- Decide whether to run another independent one-shot repair attempt. Do not
  impose a minimum edit count after seeing attempt 02; that would change the
  protocol in response to the result.
- Run the bounded tool-assisted repair condition if it remains part of the
  paper comparison.
- Resume the from-scratch condition only after choosing a provider setting that
  can reliably return the full dense state.
- Run the planned Astra conditions using the same frozen protocols.
- Add completed conditions to the final aggregate tables, figures, and paper
  discussion. Report failed and interrupted attempts rather than deleting them.

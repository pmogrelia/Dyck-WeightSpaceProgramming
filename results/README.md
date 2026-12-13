# Experiment results

## Start here

- [Final test comparison](final_comparison/README.md) has the figure, scores,
  saved scratch programs, and gradient fine-tune from the shared repair baseline.
- [Replay the comparison locally](../README.md#reproduce-the-paper-results)
  with the saved checkpoint, repair edits, and scratch programs.
- [Original Grok scratch result](grok47_scratch_seed167/README.md) documents
  the first successful Grok run and its errors by depth and corruption type.
- [Original scratch follow-ups](scratch_followups/README.md) records the
  outcomes before the prompt was corrected.
- [Grok and Astra repair](repair_comparison/README.md) compares completed
  seed-167 repairs with the original trained LSTM and shows which runs
  finished for seeds 168 and 169.

On the deepest and longest test strings, the gradient-trained seed-167 LSTM
scored **81.35%** balanced accuracy. Grok's one-shot repair scored **81.05%**,
and Grok's from-scratch LSTM scored **99.80%**. The scratch result comes from one
successful attempt. [Detailed scores and intervals](grok47_scratch_seed167/tables.md)

## Coverage

The three original LSTM baselines were trained and evaluated. The matched
fine-tuning and the complete repair comparison use seed 167. The per-seed
repair tables identify the additional completed and budget-limited attempts.
[Experiment status](../EXPERIMENT_STATUS.md)

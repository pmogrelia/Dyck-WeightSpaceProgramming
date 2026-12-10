# Experiment results

## Start here

- [Grok from scratch vs. gradient training](grok47_scratch_seed167/README.md)
  shows the main result, explains the setup, and includes the generated weights
  and instructions for scoring them locally.
- [Scratch follow-up results](scratch_followups/README.md) compares the scored
  Grok and Astra models and records the outcome of each additional attempt.
- [Grok and Astra repair](repair_comparison/README.md) compares completed
  seed-167 repairs with the original trained LSTM and shows which runs
  finished for seeds 168 and 169.

On the deepest and longest test strings, the gradient-trained seed-167 LSTM
scored **81.35%** balanced accuracy. Grok's one-shot repair scored **81.05%**,
and Grok's from-scratch LSTM scored **99.80%**. The scratch result comes from one
successful attempt. [Detailed scores and intervals](grok47_scratch_seed167/tables.md)

## What remains

The conventional fine-tuning comparison is pending. The three original LSTM
baselines have been trained and evaluated. Some later repair runs exhausted
their budgets, so the repair results do not form a complete three-seed
comparison. [Experiment status](../EXPERIMENT_STATUS.md)

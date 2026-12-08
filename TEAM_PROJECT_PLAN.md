# Dyck Weight-Space Programming: Team Project Plan

This document is a starting point for our group call. The main goal is to make
the remaining design decision together, divide the work clearly, and agree on
how the pieces will reconnect. The proposed split is flexible; we can adjust it
around everyone's interests and availability.

## What we are trying to learn

Our central question is whether an LLM can improve a small model's handling of
Dyck-2 structure by editing its weights directly, and how that compares with
ordinary gradient-based training.

The core language and dataset infrastructure is already in the repository. It
validates Dyck-2 strings, generates matched valid/invalid pairs, supports depths
1-8, prevents split leakage, and records both sequence labels and prefix-level
information. This work is intentionally compatible with either direction below.

## The decision we need to make on the call

There are two related decisions, but they should not be treated as the same
decision.

### 1. What task should the model perform?

| Acceptor / classifier | Next-token language model |
| --- | --- |
| Predict whether a complete string is valid. | Predict the next bracket from each prefix. |
| Cleaner success criterion and simpler metrics. | Closer to conventional language modeling. |
| Smaller output and easier initial experiment. | Provides a richer signal at every token. |
| Minimal pairs can be evaluated directly. | Minimal pairs are compared using sequence probability or surprisal. |

### 2. What architecture should perform it?

| RNN / GRU / LSTM | Small Transformer |
| --- | --- |
| Fewer parameters and a natural sequential bias. | More directly connected to modern language models. |
| Easier to serialize and expose to a weight-editing LLM. | Matches the architecture described in our original brief. |
| Prior Dyck work gives us useful comparisons. | May require a larger weight-editing context and budget. |

The objective and architecture are independent: an RNN or Transformer can be
used as either an acceptor or a next-token model.

### Suggested decision rule

We should choose the smallest experiment that still answers an interesting
question and that we can run repeatedly. A reasonable low-risk primary design
is a small recurrent acceptor, with a Transformer or next-token experiment as a
stretch comparison. We should only choose a larger design if we are confident
that its weights fit comfortably into the editing workflow and our available
API budget.

Before ending the call, we should write down one sentence fixing:

> Our primary target model is a **[architecture]** trained as a **[task]**.

## Suggested four-person work split

These areas can move mostly in parallel after the primary design is chosen.

### A. Language and dataset quality

- Review the existing generator and fixture data.
- Generate the final train, validation, in-distribution, and depth-generalization datasets.
- Check class balance, depth/length coverage, corruption types, and leakage reports.
- Document the final dataset configuration so every experiment uses the same data.

**Handoff:** versioned dataset files and a short data-summary table.

### B. Target model and conventional-training baseline

- Implement the chosen model and task head.
- Train the initial shared checkpoint and record all hyperparameters.
- Establish baseline performance before adaptation.
- Fine-tune copies of the shared checkpoint using conventional gradient descent.
- Save reproducible checkpoints and training curves.

**Handoff:** baseline and fine-tuned checkpoints plus their training logs.

### C. Weight-space programming workflow

- Export the shared checkpoint in a compact, readable representation.
- Prepare the editing prompt with the architecture, goal, and permitted evidence.
- Validate every returned edit for parameter name, shape, type, and numerical sanity.
- Record API model, tokens, cost, runtime, and exact parameter changes.
- Save each edited checkpoint without overwriting its source checkpoint.

**Handoff:** edited checkpoints, prompts/responses, and a parameter-change report.

### D. Experiment integration, analysis, and paper

- Freeze the comparison protocol once the task decision is made.
- Run the same held-out tests on baseline, fine-tuned, and weight-edited models.
- Aggregate results across seeds and break them down by depth, length, and error type.
- Produce the main tables and plots.
- Maintain the paper outline, integrate everyone's methods/results notes, and verify references.
- Make sure the final paper links to this repository and that the repository is understandable.

**Handoff:** final result tables/figures, analysis notes, and an assembled draft.

## How the work reconnects

```text
Final task + architecture decision
              |
              v
      Shared dataset and checkpoint
        /          |           \
       v           v            v
  Baseline     Fine-tuning   Weight editing
        \          |           /
         \         |          /
          v        v         v
       One held-out comparison and analysis
                      |
                      v
                Final paper + code
```

The key fairness rule is that all three conditions start from the same model
architecture and shared checkpoint, use the same held-out test sets, and differ
only in how adaptation occurs.

## Minimum result we need

Even if weight editing does not improve the model, the project is still useful
if we can report a controlled comparison. At minimum, we should have:

- one clearly specified target task and architecture;
- a shared starting checkpoint;
- baseline, fine-tuned, and weight-edited conditions;
- held-out results within the training-depth range and at unseen depths;
- exact records of seeds, prompts, API cost, and parameter changes;
- an honest discussion of failures and limitations;
- runnable, documented code linked from the paper.

## Proposed call agenda

1. Confirm the research question and what counts as a successful project.
2. Choose the primary task: acceptor or next-token prediction.
3. Choose the target architecture: recurrent model or Transformer.
4. Sanity-check model size against the weight-editing context and budget.
5. Adjust and assign the four focus areas above.
6. Agree on checkpoint/data interfaces and the next group check-in.

The most important outcome of the call is not choosing the most ambitious
experiment. It is leaving with one controlled experiment, four clear focus
areas, and shared expectations about how the results will be combined.

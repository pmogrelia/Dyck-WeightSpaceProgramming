# Dyck Weight-Space Programming: Decisions and Next Steps

## What we are building

We want to test whether an LLM can improve a small model's handling of Dyck-2
structure by directly editing its weights, compared with ordinary fine-tuning.

The repository already has the shared language and dataset foundation. It
validates Dyck-2 strings, creates matched valid/invalid examples, controls for
depth, and checks for data leakage.

## The decision we need to make

There are two separate choices. Either architecture can perform either task.

### Task

| Acceptor / classifier | Next-token language model |
| --- | --- |
| Predict whether a whole string is valid. | Predict the next bracket from each prefix. |
| Simpler experiment and direct minimal-pair evaluation. | Closer to standard language modeling. |
| Lower-risk primary task. | Richer training signal but more complex analysis. |

### Architecture

| RNN / GRU / LSTM | Small Transformer |
| --- | --- |
| Fewer parameters and easier weight export/editing. | Closer to modern language models. |
| Natural sequential bias and relevant prior Dyck work. | Matches our original project brief. |
| More feasible for repeated editing runs. | Likely requires more API context and budget. |

A practical low-risk choice is a small recurrent acceptor, with a Transformer
or next-token model as a stretch comparison. We should decide together based on
scientific value, implementation time, and whether the model's weights fit
comfortably into the editing workflow.

Before ending the call, we should complete this sentence:

> Our primary target is a **[architecture]** trained as a **[task]**.

## Proposed four-person work split

This is a starting proposal, not a fixed assignment.

### 1. Language and dataset

- Review the existing generator and fixture data.
- Produce the final train, validation, and generalization datasets.
- Verify balance, depth/length coverage, minimal pairs, and leakage reports.
- Draft the paper's Dyck-language and dataset-methods subsection.

**Deliverable:** versioned data, a dataset summary table, and the corresponding
methods text.

### 2. Target model and standard training

- Implement the chosen model and task head.
- Train and save the shared starting checkpoint.
- Run the baseline and conventional fine-tuning condition.
- Draft the model, training, and fine-tuning methods; summarize baseline results.

**Deliverable:** checkpoints, training logs, methods text, and a baseline-results
table or figure.

### 3. Weight-space programming

- Export the shared checkpoint in a compact format.
- Build the editing prompt and safely apply returned changes.
- Record the API model, prompts, tokens, cost, runtime, and changed parameters.
- Draft the weight-editing methods and relevant limitations or failure analysis.

**Deliverable:** edited checkpoints, edit logs, methods text, and a cost/change
summary table.

### 4. Integration, analysis, and paper

- Run the same held-out comparison on baseline, fine-tuned, and edited models.
- Summarize results by depth, length, error type, and seed.
- Draft the comparison, discussion, and conclusion sections.
- Combine everyone's sections and standardize figures, references, and terminology.

**Deliverable:** comparison figures, analysis text, and the assembled paper draft.

### Shared writing rule

Each person writes the paper section supported by their technical work. The
integration role combines and edits those sections for one consistent voice; it
does not become responsible for writing the entire paper. We should review one
another's sections before the final submission.

## How the pieces reconnect

All conditions must use the same architecture, starting checkpoint, and held-out
data. The only intended difference is how the model is adapted.

```text
Decision -> shared dataset + checkpoint
         -> baseline / fine-tuning / weight editing
         -> one held-out comparison
         -> analysis, paper, and code
```

A negative weight-editing result is still useful if the comparison is controlled
and we can clearly report where it failed.

## Call agenda

1. Confirm the research question and minimum successful result.
2. Choose acceptor versus next-token prediction.
3. Choose recurrent model versus Transformer.
4. Check model size against the editing context and budget.
5. Adjust and assign the four work areas.
6. Agree on shared interfaces and the next check-in.

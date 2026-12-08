# Dyck Weight-Space Programming: Decisions and Next Steps

## What we are building

We want to test whether an external **editing LLM** can improve a small
**target model's** handling of Dyck-2 structure by directly changing the target
model's weights, compared with ordinary fine-tuning.

There are two different models in this project:

- The **target model** is the small RNN or Transformer that performs the Dyck-2
  task and whose weights we evaluate.
- The **editing LLM** is the external API model that reads information about the
  target model and proposes weight changes.

Choosing an RNN does not remove the LLM from the experiment. It means the RNN is
the model being edited by the separate editing LLM.

The repository already has the shared language and dataset foundation. It
validates Dyck-2 strings, creates matched valid/invalid examples, controls for
depth, and checks for data leakage.

## The decision we need to make

There are two separate choices. Either architecture can perform either task.

### Task

| Acceptor / classifier | Next-token predictor |
| --- | --- |
| Predict whether a whole string is valid. | Predict the next bracket from each prefix. |
| Simpler experiment and direct minimal-pair evaluation. | Closer to standard language modeling. |
| Lower-risk primary task. | Richer training signal but more complex analysis. |

### Architecture

| RNN / GRU / LSTM | Small Transformer |
| --- | --- |
| Fewer parameters and easier weight export/editing. | Closer to modern sequence models. |
| Natural sequential bias and relevant prior Dyck work. | Matches our original project brief. |
| More feasible for repeated editing runs. | Likely requires more API context and budget. |

A practical low-risk choice is a small recurrent acceptor, with a Transformer
or next-token predictor as a stretch comparison. We should decide together based
on scientific value, implementation time, and whether the target model's weights fit
comfortably into the editing workflow.

Before ending the call, we should complete this sentence:

> Our primary target is a **[architecture]** trained as a **[task]**.

## Proposed four-person work split

This is a starting proposal, not a fixed assignment.

### 1. Language and dataset

**Starts with:** the existing language validator, generator, tests, and PRDs in
this repository.

- Read through the generator and run its tests and example command.
- Agree with the group on final depth ranges, length ranges, dataset size, class
  balance, and number of invalid examples per valid string.
- Generate and freeze the final train, validation, in-distribution test, and
  depth-generalization test sets. Save the exact configuration and seed.
- Inspect samples manually and confirm that invalid partners preserve length and
  bracket counts while actually violating nesting order.
- Check the generated quality report for duplicates, pair leakage, class
  balance, and coverage across depth, length, and corruption type.
- Give the target-model and analysis tracks the frozen dataset paths and schema.

**Paper contribution:** explain Dyck-2, minimal-pair construction, data splits,
depth/length controls, and leakage prevention. Produce a table with example and
pair counts by split and depth.

**Done when:** everyone is using one versioned dataset, its integrity checks
pass, and the data-methods subsection and summary table are ready to paste into
the paper.

### 2. Target model and standard training

**Starts with:** the group decision and frozen dataset from Track 1.

- Implement the chosen architecture and objective, including tokenization,
  output head, loss, batching, padding/masking, and checkpoint loading.
- Keep the model small enough for its weights to fit in the editing workflow.
  Record layer sizes and the exact parameter count.
- Write one reproducible training command/config with fixed seeds and logged
  hyperparameters.
- Train the shared starting target model, save the checkpoint, and verify that it
  performs above trivial baselines before adaptation.
- Copy that exact checkpoint for both adaptation conditions. Do not separately
  initialize the fine-tuned and weight-edited models.
- Run conventional fine-tuning and save its checkpoint, learning curves, and
  training log. Repeat across agreed seeds if time permits.

**Paper contribution:** describe the architecture, objective, parameter count,
initial training, optimizer, fine-tuning procedure, hyperparameters, seeds, and
compute. Produce the baseline/fine-tuning training figure or table.

**Done when:** the shared and fine-tuned checkpoints can be recreated from one
documented command and are ready for the same held-out comparison.

### 3. Weight-space programming

**Starts with:** the shared checkpoint from Track 2 and an adaptation/error set
that does not include held-out test examples.

- Export the target architecture and weights in a compact, deterministic format and
  estimate the prompt size before making paid calls.
- Decide with the group what the editing LLM may see: target architecture and weights,
  task description, selected adaptation examples/errors, and no held-out data.
- Write and version the exact prompt and response-processing procedure.
- Validate every returned edit for parameter name, shape, type, finite values,
  and allowed scope before applying it to a copy of the shared checkpoint.
- Run the agreed editing attempts without changing the protocol after seeing
  held-out results.
- Record the editing model/provider, prompts and responses, token usage, cost, runtime,
  parameters changed, percentage changed, and change magnitudes.

**Paper contribution:** describe the editing model, information provided,
prompt, number of attempts, safeguards, cost, and changed parameters. Write the
track-specific failure/limitation notes and produce a cost/change summary table.

**Done when:** each edited checkpoint is traceable to a saved source checkpoint,
prompt, response, and validated parameter diff.

### 4. Integration, analysis, and paper

**Starts with:** the frozen data plus baseline, fine-tuned, and edited checkpoints.

- After the task decision, define the shared scoring rule and metrics before
  running final tests. Keep held-out data out of all training and editing steps.
- Build one evaluation command that loads any condition and produces the same
  prediction and metric files.
- Run all conditions on the same in-distribution and generalization sets.
- Break results down by depth, length, corruption/error type, and seed; report
  averages and variability when multiple seeds are available.
- Create the main comparison table and the smallest set of useful figures.
- Collect each person's paper section, resolve inconsistent terminology, verify
  citations, add the repository link, and check that claims match saved results.

**Paper contribution:** write the comparison results, discussion, limitations,
and conclusion. Coordinate the final abstract and introduction after the results
are known.

**Done when:** one command reproduces the final comparison, every main claim is
backed by a table/figure or logged result, and the combined paper is ready for a
full-group read-through.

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
3. Choose the target architecture: recurrent model or Transformer.
4. Check the target-model size against the editing LLM's context and budget.
5. Adjust and assign the four work areas.
6. Agree on shared interfaces and the next check-in.

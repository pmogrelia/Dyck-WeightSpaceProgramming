# Dyck Weight-Space Programming: Decisions and Next Steps

## What we are building

We want to test whether an external **editing LLM** can improve a small
**target model's** handling of Dyck-2 structure by directly changing the target
model's weights, compared with ordinary fine-tuning.

There are two different models in this project:

- The **target model** is our small GRU acceptor, which performs the Dyck-2 task
  and whose weights we evaluate.
- The **editing LLM** is the external API model that reads information about the
  target model and proposes weight changes.

Choosing an RNN does not remove the LLM from the experiment. It means the RNN is
the model being edited by the separate editing LLM.

The repository already has the shared language and dataset foundation. It
validates Dyck-2 strings, creates matched valid/invalid examples, controls for
depth, and checks for data leakage.

## Decision from the group meeting

Our primary target is a **one-layer GRU trained as a binary acceptor**. It uses
a 32-dimensional embedding, hidden size 64, and a binary head, for exactly
19,105 trainable parameters. This is now the shared model for the baseline,
fine-tuning, and weight-editing conditions.

The remaining group decisions are the training hyperparameters, editing
provider/model, editing-attempt budget, and edit-scope limits. The alternatives
below are retained as rationale and possible stretch work, not open blockers.

## Alternatives considered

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

### Architecture-size assumptions and recommendations

The estimates below assume a seven-token model vocabulary (four brackets plus
padding, beginning, and end tokens) and a maximum modeled length of 64. Parameter
counts are approximate but follow the standard PyTorch [GRU parameter
shapes](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) and
[Transformer encoder
layer](https://docs.pytorch.org/docs/main/generated/torch.nn.modules.transformer.TransformerEncoderLayer.html).

| Option | Concrete configuration | Approx. parameters | Relative implementation complexity |
| --- | --- | ---: | --- |
| **Recommended RNN acceptor** | 32-d embedding, one unidirectional GRU layer with hidden size 64, binary head | 19k | Low |
| RNN next-token predictor | 64-d embedding, one unidirectional GRU layer with hidden size 128, seven-token head | 76k | Low-medium |
| **Recommended Transformer acceptor** | two encoder layers, width 64, four heads, feed-forward width 128, classification token | 72k | Medium |
| Transformer next-token predictor | two causal layers, width 64, four heads, feed-forward width 256, seven-token head | 105k | Medium-high |
| Transformer size to avoid initially | four layers, width 128, four heads, feed-forward width 256 | 540k | High for this project |

The complexity difference is not mainly writing the layer constructor:

- The GRU acceptor needs an embedding, one recurrent layer, the final hidden
  state, and a binary head. It has the fewest masking and pooling decisions.
- A GRU next-token model uses the hidden state at every position and shifted
  token targets. It must remain unidirectional so it cannot see future tokens.
- A Transformer acceptor additionally needs positional embeddings, padding
  masks, and a clearly specified pooling/classification-token rule.
- A Transformer next-token model also needs a correct causal mask and
  sequence-probability calculation for minimal-pair comparisons.

**Suggested RNN:** use a one-layer GRU rather than a vanilla RNN or LSTM. It is
more robust than a vanilla recurrent layer while using fewer gates and weights
than an LSTM. Keep it unidirectional for a cleaner comparison and so the same
core can support next-token prediction. If matching a prior linear-RNN paper is
important, add that model later as a small secondary baseline rather than making
it the only target.

**Suggested Transformer:** use a small model built from two
`TransformerEncoderLayer` blocks. For the acceptor, prepend a classification
token and use a bidirectional padding mask. For next-token prediction, use the
same basic blocks with a causal attention mask and token-level output head. Set
the feed-forward width explicitly; PyTorch's reference layer defaults to 2048,
which is unnecessarily large here.

#### Weight-export implications

The binary float files are small, but decimal text is not. If each scalar plus
formatting takes roughly 5-10 editing-LLM tokens, the weight payload alone is:

| Target size | Float32 weight file | Very rough raw-text payload |
| ---: | ---: | ---: |
| 19k parameters | about 75 KB | about 0.10-0.19 million tokens |
| 72k-76k parameters | about 0.28-0.30 MB | about 0.36-0.76 million tokens |
| 105k parameters | about 0.41 MB | about 0.52-1.05 million tokens |
| 540k parameters | about 2.1 MB | about 2.7-5.4 million tokens |

These token estimates are deliberately rough and depend heavily on precision
and serialization format. They assume weights are pasted as text. If the editing
LLM instead receives a Python/file tool and selectively inspects tensors, the
context burden changes. The original [weight-space programming
experiments](https://weightspaceprogramming.tech/research/sparks-weight-space-programming/)
also varied tool and execution access, so our paper must state our exact setup.

**Overall suggestion:** use the 19k-parameter GRU acceptor as the primary target
unless the group strongly prefers the language-modeling question. It is the
fastest to implement, easiest to expose completely to the editing LLM, and least
likely to turn context size into the main experimental result. If the project
needs a Transformer, use the 72k-parameter acceptor and avoid the 540k option.

### Rough compute estimate on an M5 MacBook Air

These are planning estimates, not measured benchmarks. They assume the base M5
Air with 16 GB unified memory, a small dataset of roughly 10,000-50,000 strings,
sequence lengths under about 32 tokens, and target models no larger than roughly
2 million parameters. Apple's base M5 Air has a 10-core CPU and 8-core GPU; GPU
and memory configurations vary by model. See the [M5 MacBook Air technical
specifications](https://support.apple.com/en-us/126320).

| Primary design | One base-training run | Full three-seed local experiment* |
| --- | ---: | ---: |
| 19k-parameter GRU acceptor | about 1-5 minutes | about 15-45 minutes |
| 76k-parameter GRU next-token predictor | about 3-10 minutes | about 30-90 minutes |
| 72k-parameter Transformer acceptor | about 5-20 minutes | about 45 minutes-2 hours |
| 105k-parameter Transformer next-token predictor | about 15-45 minutes | about 2-5 hours |

\*The full estimate includes base training, conventional fine-tuning, and local
evaluation across three seeds. It does not include editing-LLM API calls.

Other expected timings:

- Dataset generation, integrity checks, and ordinary evaluation should take
  seconds to a few minutes.
- Exporting, validating, and applying one weight edit locally should take less
  than a minute for these model sizes.
- Each editing-LLM call may take roughly 1-10 minutes of wall-clock time,
  depending on provider latency and response length. Ten attempts could add
  approximately 15-90 minutes, but API context limits and cost are more likely
  to be constraints than the laptop.
- If the model grows beyond a few million parameters, weight serialization and
  API context size may become impractical before local training becomes
  impossible.

The model owner should time one short pilot run on the actual laptop, multiply
by the planned epochs/seeds, and replace these estimates before final scheduling.

A practical low-risk choice is a small recurrent acceptor, with a Transformer
or next-token predictor as a stretch comparison. We should decide together based
on scientific value, implementation time, and whether the target model's weights fit
comfortably into the editing workflow.

Decision recorded: our primary target is a **GRU trained as a binary acceptor**.

## Proposed four-person work split

This is a starting proposal, not a fixed assignment.

### 1. Language and dataset

**Already done:** the Dyck-2 validator, canonical vocabulary, four corruption
families, quota-driven generator, frozen 2,600-record master corpus, split
manifests, and leakage/checksum audits are implemented and tested.

**Starts with:** the frozen architecture-neutral master corpus and its validator,
generator, tests, and PRDs in this repository.

- Read through the generator and run its tests and example command.
- Review the master corpus configuration, quotas, corruption families, and
  base-training/adaptation/validation/test boundaries with the group.
- Review the implemented binary-acceptor view and confirm it does not change
  master records, pair groups, or held-out assignments.
- Inspect samples manually and confirm that invalid partners preserve length and
  bracket counts while actually violating nesting order.
- Check the generated quality report for duplicates, pair leakage, class
  balance, and coverage across depth, length, and corruption type.
- Give the target-model and analysis tracks the frozen dataset paths and schema.

**Paper contribution:** explain Dyck-2, minimal-pair construction, data splits,
depth/length controls, and leakage prevention. Produce a table with example and
pair counts by split and depth.

**Done when:** everyone is using task-specific views derived from the same
versioned master corpus, its integrity checks pass, and the data-methods
subsection and summary table are ready to paste into the paper.

### 2. Target model and standard training

**Already done:** the shared token IDs, data boundaries, architecture-size
options, parameter estimates, and M5 Air runtime estimates are documented. The
exact 19,105-parameter GRU acceptor, batch interface, checkpoint contract, and
training-owner handoff are implemented. No target model has been trained yet.

**Starts with:** `MODEL_HANDOFF.md`, the shared GRU implementation, and the
frozen dataset from Track 1.

- Use the shared GRU architecture, acceptor adapter, batching, padding, and
  checkpoint loader; add the training loss and optimizer loop around them.
- Keep the model small enough for its weights to fit in the editing workflow.
  Record layer sizes and the exact parameter count.
- Write one reproducible training command/config with fixed seeds and logged
  hyperparameters.
- Time a short pilot run on the actual M5 Air and update the planning estimate
  before launching the full seed sweep.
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

**Already done:** the adaptation split, held-out access rules, run-log template,
exact GRU/checkpoint contract, deterministic full-weight export, versioned
editing prompt, sparse-edit schema, safety validation, edit application, and
change report are implemented. Paid editing calls and trained-checkpoint runs
have not happened yet.

**Starts with:** the exact trained checkpoint and manifest returned by Track 2,
plus an adaptation/error set that does not include held-out test examples.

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

**Already done:** the master corpus has sealed in-distribution and generalization
splits, depth/length/corruption metadata, matched-depth reports, and reproducible
manifests. Decision-specific evaluation metrics and results do not exist yet.

**Starts with:** the frozen data plus baseline, fine-tuned, and edited checkpoints.

- Define the acceptor scoring threshold and shared metrics before running final
  tests. Keep held-out data out of all training and editing steps.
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

# PRD 004: GRU Acceptor and Weight-Editing Handoff

## Status

Implemented and verified, then superseded as the primary target by PRD 005. The
GRU remains a tested fallback; the checkpoint/editing contract now supports both
GRU and LSTM targets.

## Purpose

Turn the group decision—RNN acceptor—into one exact target that Track 2 can
train and Track 3 can edit. Neither person should independently recreate the
model or invent a checkpoint format.

## Ownership boundary

- **Track 3 owns:** the model/checkpoint contract, deterministic weight export,
  versioned prompt, response validation, safe edit application, and edit report.
- **Track 2 owns:** optimization, hyperparameters, seeds, baseline training,
  conventional fine-tuning, and delivery of trained checkpoints using this
  contract.
- **Shared rule:** baseline, fine-tuned, and weight-edited conditions use the
  same model class and the adaptation conditions begin from the same trained
  source-checkpoint checksum.

## Frozen target

- Seven-token vocabulary from PRD 003.
- Binary whole-string acceptor objective.
- 32-dimensional embedding.
- One-layer, unidirectional GRU with hidden size 64.
- Linear 64-to-1 classifier head producing one logit.
- Padding is excluded with packed sequences.
- Exactly 19,105 trainable parameters.

The model consumes raw bracket-token IDs without BOS or EOS. Labels are zero or
one; Track 2 should use binary cross-entropy with logits.

## Functional requirements

1. Load only records authorized for the requested experiment stage.
2. Convert master records to immutable acceptor examples without changing pair
   or split assignments.
3. Provide one model implementation and batch collation contract.
4. Save config, state dictionary, metadata, checksum, shapes, and parameter
   count with every checkpoint.
5. Reject checkpoints with unexpected names, shapes, dtypes, architectures, or
   non-finite values.
6. Export all weights in deterministic JSON tied to the source-checkpoint hash.
7. Accept only versioned sparse edits tied to that exact hash.
8. Reject unknown parameters, invalid/duplicate indices, non-finite or overly
   large values, and edits beyond the configured change fraction.
9. Save edited weights to a new checkpoint and report changed count, fraction,
   delta magnitudes, parent hash, edit hash, and output hash.

## Handoff to Track 2

Track 2 installs the model extra, imports `GRUAcceptor`, and trains it using
`base_train`. The resulting checkpoint must be written with `save_checkpoint`.
Track 2 gives Track 3 the checkpoint and its manifest; Track 3 verifies the
checksum before export. Conventional fine-tuning and WSP both copy that exact
checkpoint before adaptation.

## Acceptance criteria

- [x] Model config is checked in and versioned.
- [x] Parameter count is exactly 19,105.
- [x] Variable-length padded batches produce one logit per example.
- [x] Acceptor loading obeys the split-visibility policy.
- [x] Checkpoints round-trip without changing outputs.
- [x] Weight snapshots contain every named scalar and source checksum.
- [x] A valid sparse edit changes only declared scalars and writes a new file.
- [x] Wrong hashes, names, indices, shapes, dtypes, and non-finite values fail.
- [x] Prompt and response formats are versioned and paper-ready.

## Work remaining after handoff

1. Track 2 trains and returns the shared source checkpoint.
2. Track 3 builds an adaptation-error summary without held-out data.
3. The group fixes provider/model, number of calls, allowed edit scope, maximum
   changed fraction, and cost cap before the first paid call.
4. Track 3 saves prompts, raw responses, validation reports, and edited
   checkpoints for every attempt.

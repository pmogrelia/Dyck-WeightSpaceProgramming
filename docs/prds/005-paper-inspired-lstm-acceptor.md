# PRD 005: Paper-Inspired LSTM Acceptor

## Status

Implemented and verified. This is the primary target-model contract.

A non-final seed-167 smoke pilot trained only on `base_train` and checked
`validation`. With class-weighted loss it reached 100% training balanced
accuracy and 99.4% validation balanced accuracy. This confirms basic
learnability but is not a final experimental result.

## Decision

Use a small LSTM, which is a type of RNN, for the binary whole-string acceptor.
The model size is inspired by Hewitt et al. (2020), "RNNs can generate bounded
hierarchical languages with optimal memory."

Paper: https://aclanthology.org/2020.emnlp-main.156/

This project is **not** a direct replication. The source paper studies LSTMs as
next-token language generators and mainly tests length extrapolation at a fixed
depth bound. We adapt its recurrent memory scale to binary acceptance and test
generalization from training depths 1-4 to held-out depths 5-8.

## Architecture

The paper uses the LSTM hidden-size rule
`3 * m * ceil(log2(k)) - m`, where `k` is the number of bracket types and `m`
is the bounded depth. With Dyck-2 (`k=2`) and our maximum evaluated depth of
eight (`m=8`), the result is 16 hidden units.

- Frozen seven-token vocabulary.
- Embedding dimension `2k + 10 = 14`, matching the paper's empirical setup.
- One unidirectional LSTM layer.
- Hidden size 16.
- Final hidden state passed to a 16-to-1 binary classifier.
- Raw bracket IDs only; no BOS or EOS.
- Exactly 2,163 trainable parameters.
- `BCEWithLogitsLoss` for training; sigmoid is applied only for scoring.

## Why this replaces the GRU as primary

- It gives the architecture a direct literature motivation.
- Its capacity is linked to the full tested depth range rather than chosen
  arbitrarily.
- Its 2,163 weights are much easier to provide to an editing LLM than the
  19,105-weight GRU.
- The smaller target reduces prompt size, API cost, and opportunities for an
  invalid edit.

The GRU remains available as a fallback if the LSTM cannot learn the base task
in the Track 2 pilot.

## Ownership and handoff

- Track 2 trains `LSTMAcceptor` on `base_train`, records hyperparameters, and
  saves the result with the shared `save_checkpoint` function.
- Track 3 receives the `.pt` file and manifest, verifies its checksum, exports
  its full weights, and applies only validated edits.
- Fine-tuning and WSP must copy the same trained source checkpoint before using
  the adaptation split.
- No held-out test examples may appear in training, prompts, or editing feedback.

## Acceptance criteria

- [x] The paper-based size calculation is explicit and tested.
- [x] The config fixes `k=2`, maximum evaluated depth 8, input size 14, and
  hidden size 16.
- [x] The model has exactly 2,163 trainable parameters.
- [x] Variable-length padded batches produce one logit per string.
- [x] Checkpoint save/load preserves model outputs.
- [x] The weight snapshot contains every LSTM parameter and source checksum.
- [x] Validated sparse edits work with the LSTM checkpoint.
- [x] The GRU checkpoint path remains supported as a fallback.
- [x] A reproducible smoke pilot beats the 50% balanced-accuracy baseline.

## Remaining experiment work

1. Track 2 independently reproduces the pilot, chooses the final training
   protocol, and returns the versioned baseline checkpoints.
2. If the final multi-seed training is unstable, the group records that result
   and uses the already implemented GRU fallback.
3. Track 3 fixes the editing provider, call count, allowed parameter scope,
   maximum changed fraction, and dollar cap before paid calls.

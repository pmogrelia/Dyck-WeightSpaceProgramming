# Dyck Weight-Space Programming

This repository compares conventional training with LLM-driven weight editing
on Dyck languages. The chosen primary target is a paper-inspired binary LSTM
acceptor: a 14-dimensional embedding, one unidirectional LSTM layer with hidden
size 16, and a binary head (2,163 trainable parameters).

The language and dataset layers remain framework-independent. PyTorch is an
optional dependency used only for the agreed target model and weight-editing
workflow.

## Implemented foundation

- Exact Dyck-2 validation with explicit error types.
- Stable seven-token vocabulary with pure-Python encode/decode helpers.
- Prefix analysis and legal-next-token annotations.
- Exhaustive and seeded valid-string generation.
- Exact configurable quotas over feasible depth/length strata.
- Four documented invalid-example families with preservation metadata.
- Separate pair-level base-training, adaptation, validation, and sealed tests.
- Enforced data-visibility policy and model-independent run-log schema.
- Duplicate, contradictory-label, and split-leakage audits.
- JSONL datasets with reproducibility manifests and quality reports.
- One-shot and bounded tool-assisted WSP harnesses with adaptation-only
  diagnostics, strict edit validation, resumable state, and provenance logs.
- A separate one-shot from-scratch WSP harness that generates and validates
  every LSTM parameter without loading a source checkpoint or data split.

The short instructions for the training owner are in
[MODEL_HANDOFF.md](MODEL_HANDOFF.md).
The editing workflows are documented in
[HARNESS_GUIDE.md](HARNESS_GUIDE.md).
The from-scratch workflow is documented independently in
[SCRATCH_HARNESS_GUIDE.md](SCRATCH_HARNESS_GUIDE.md).

## Results

Start with the [results overview](results/README.md) for the trained-LSTM
baseline, gradient fine-tuning, and the Grok and Astra scratch and repair
comparisons.

## Grammar

Dyck-2 uses two matching bracket types: `()` and `[]`. A sequence is valid when
every closing bracket matches the most recent unmatched opening bracket, no
prefix closes an empty stack, and the stack is empty at the end. An optional
`<eos>` token is supported.

Depth restrictions are treated as experimental policy rather than part of the
base grammar. This allows the same implementation to create training examples
at depths 1-4 and generalization examples at depths 5-8.

## Canonical vocabulary

The stable model-interface IDs are `<pad>=0`, `<bos>=1`, `<eos>=2`, `(` = 3,
`)` = 4, `[` = 5, and `]` = 6. PAD and BOS are adapter tokens rather than Dyck
grammar symbols.

## Data visibility

| Split | Permitted use |
| --- | --- |
| `base_train` | initial target-model training |
| `adaptation` | conventional fine-tuning and weight editing |
| `validation` | model selection and threshold calibration |
| `test_*` | sealed final evaluation only |

The visibility contract is enforced in `dyck.protocol`; matched records sharing
a pair ID always remain in the same split. Future runs can start from
`configs/run_record_template.json` and are validated by the shared `RunRecord`
schema.

## Run the tests

The test suite uses Python's standard library and requires no external packages.

```bash
python3 -m unittest discover -s tests -v
```

## Generate a dataset

From a checkout, either install the package or set `PYTHONPATH`:

```bash
PYTHONPATH=src python3 -m dyck.cli \
  --output-dir data/generated/example \
  --seed 167 \
  --valid-count 100 \
  --invalid-per-corruption 1 \
  --min-length 4 \
  --max-length 16 \
  --min-depth 1 \
  --max-depth 8
```

The output directory contains:

- `records.jsonl`: symbolic examples and annotations.
- `config.json`: complete generation configuration.
- `quality_report.json`: distributions and integrity-audit results.
- `manifest.json`: version, provenance, counts, and file checksums.

The frozen records are converted to binary acceptor examples by
`dyck.acceptor` without modifying their pair or split assignments.

## Use the agreed LSTM acceptor

```bash
python3 -m pip install -e '.[model]'
```

`dyck.lstm_acceptor.LSTMAcceptor` is the shared primary implementation for
baseline, fine-tuned, and weight-edited conditions. Its size follows the memory
rule in [Hewitt et al. (2020)](https://aclanthology.org/2020.emnlp-main.156/),
adapted from next-token generation to whole-string acceptance. The earlier GRU
remains available as a fallback. `dyck.weight_editing` supports both models.

## Reproduce the frozen master dataset

```bash
PYTHONPATH=src python3 -m dyck.cli \
  --config configs/master_dataset_v1.json \
  --output-dir data/master/v1
```

The master corpus covers lengths 4-24, depths 1-8, exact depth/length quotas,
all four corruption families, a dedicated adaptation split, and separate depth,
length, and combined generalization tests.

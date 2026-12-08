# Dyck Weight-Space Programming

This repository contains the experimental foundation for comparing conventional
training with LLM-driven weight editing on Dyck languages.

The current implementation deliberately stops before the model decision. Its
language and dataset layers work with symbolic tokens and have no dependency on
an RNN, Transformer, or machine-learning framework.

## Implemented foundation

- Exact Dyck-2 validation with explicit error types.
- Prefix analysis and legal-next-token annotations.
- Exhaustive and seeded valid-string generation.
- Round-robin targeting of every requested depth stratum.
- Matched invalid examples created by closing-order corruption.
- Deterministic pair-level train/validation/generalization splits.
- Duplicate, contradictory-label, and split-leakage audits.
- JSONL datasets with reproducibility manifests and quality reports.

The implementation follows:

- [PRD 001](docs/prds/001-formal-language-setup.md)
- [PRD 002](docs/prds/002-dataset-generation.md)

## Grammar

Dyck-2 uses two matching bracket types: `()` and `[]`. A sequence is valid when
every closing bracket matches the most recent unmatched opening bracket, no
prefix closes an empty stack, and the stack is empty at the end. An optional
`<eos>` token is supported.

Depth restrictions are treated as experimental policy rather than part of the
base grammar. This allows the same implementation to create training examples
at depths 1-4 and generalization examples at depths 5-8.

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
  --invalid-per-valid 1 \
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

The generated records can later be converted by separate adapters into binary
acceptor examples or shifted next-token examples for either an RNN or a
Transformer.

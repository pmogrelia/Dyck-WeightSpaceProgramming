# Dyck Weight-Space Programming

This repository contains the experimental foundation for comparing conventional
training with LLM-driven weight editing on Dyck languages.

The current implementation deliberately stops before the model decision. Its
language and dataset layers work with symbolic tokens and have no dependency on
an RNN, Transformer, or machine-learning framework.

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

The implementation follows:

- [PRD 001](docs/prds/001-formal-language-setup.md)
- [PRD 002](docs/prds/002-dataset-generation.md)
- [PRD 003](docs/prds/003-predecision-experiment-foundation.md)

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

The generated records can later be converted by separate adapters into binary
acceptor examples or shifted next-token examples for either an RNN or a
Transformer.

## Reproduce the frozen master dataset

```bash
PYTHONPATH=src python3 -m dyck.cli \
  --config configs/master_dataset_v1.json \
  --output-dir data/master/v1
```

The master corpus covers lengths 4-24, depths 1-8, exact depth/length quotas,
all four corruption families, a dedicated adaptation split, and separate depth,
length, and combined generalization tests.

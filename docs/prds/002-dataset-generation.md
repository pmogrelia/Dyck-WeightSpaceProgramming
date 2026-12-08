# PRD 002: Architecture-Neutral Dyck-2 Dataset Generation

## Status

Implemented and verified; depends on completed PRD 001. **Completion: 100% of
this PRD's scoped requirements.**

The architecture-neutral dataset foundation is submission-ready. Final corpus
size and model-specific batching remain intentional group decisions, not missing
deliverables.

### Implementation evidence

| Scope | Implementation | Verification |
| --- | --- | --- |
| Exact and seeded valid generation | `src/dyck/generation.py` | enumeration and deterministic-generation tests |
| Matched corruption catalog | `src/dyck/corruptions.py` | preservation and invalidity tests |
| Versioned portable record schema | `src/dyck/dataset_schema.py` | write/read round-trip test |
| Prefix targets and structural metadata | generation and PRD 001 analysis | pair and prefix-target tests |
| Pair-level splits and leakage audits | `src/dyck/splits.py` | split, gap, and leakage tests |
| Manifests, checksums, composition report | `src/dyck/io.py` | reproducibility and integrity tests |
| CLI, documentation, and small fixture | `src/dyck/cli.py`, `README.md`, `data/fixtures/tiny/` | end-to-end generation smoke run |

## Purpose

Build a deterministic pipeline that produces controlled Dyck-2 examples and matched invalid counterparts without assuming an RNN, Transformer, acceptor, or next-token objective.

Each generated example will carry enough sequence-level and prefix-level information to support either experimental direction after the pending decisions are made.

## Problem statement

The dataset must test hierarchical structure rather than allow models to exploit bracket counts, class imbalance, duplicated strings, length differences, or leakage between matched examples. It must also support future depth- and length-generalization experiments without regenerating the underlying corpus.

## Goals

- Generate valid Dyck-2 strings under explicit length and depth constraints.
- Produce minimally altered invalid strings that preserve length and global bracket counts where possible.
- Validate every record through the PRD 001 language implementation.
- Store sequence validity, structural metadata, matched-pair provenance, and prefix targets.
- Create deterministic dataset partitions with pair-level leakage prevention.
- Produce manifests that make every dataset version reproducible.
- Keep symbolic data independent of model tokenization and tensor formats.

## Non-goals

- Selecting or training an RNN or Transformer.
- Selecting acceptor classification or next-token prediction as the primary task.
- Selecting the final evaluation metrics.
- Creating model-specific batches, padding masks, or embeddings.
- Calling an editing LLM or modifying model weights.
- Claiming that one sampling distribution is linguistically natural.

## Inputs

The generator must accept a versioned configuration containing at least:

- random seed
- number of bracket types, initially fixed to 2
- minimum and maximum bracket-token length
- allowed maximum-depth range
- requested number of valid base strings
- requested invalid examples per enabled corruption family
- enabled corruption types
- duplicate policy
- split proportions or explicit split specifications
- whether to include `<eos>` in serialized tokens

The configuration must be saved with the output dataset.

## Canonical record schema

Records should be stored in JSON Lines for readability and portability. Each record must contain:

```json
{
  "schema_version": "2.0",
  "example_id": "stable-id",
  "pair_id": "stable-pair-id",
  "source_valid_id": null,
  "tokens": ["(", "[", "]", ")"],
  "is_valid": true,
  "length": 4,
  "max_depth_reached": 2,
  "reference_depth": 2,
  "token_counts": {"(": 1, ")": 1, "[": 1, "]": 1},
  "corruption_type": null,
  "corruption_properties": {},
  "first_error_index": null,
  "prefix_targets": [],
  "split": "base_train",
  "generation_config_id": "stable-config-id"
}
```

### Field semantics

- `example_id` identifies one exact token sequence and annotation set.
- `pair_id` groups a valid base string with its invalid counterpart or counterparts.
- `source_valid_id` is null for a valid base record and points to it for a derived invalid record.
- `max_depth_reached` is calculated from the record itself.
- `reference_depth` is the maximum depth of the valid base record and is copied to its invalid partners for matched analysis.
- `corruption_properties` records which controls an invalid construction preserves.
- `prefix_targets` contains PRD 001 prefix analysis in an objective-neutral symbolic form.
- `split` is assigned to the whole pair group, never independently per record.

The final schema may normalize nested fields, but these semantics must be retained.

## Functional requirements

### FR-1: Valid-string generation

Support at least one exact/enumerative strategy for small bounds and one seeded sampling strategy for larger bounds.

Every accepted valid string must:

- pass the PRD 001 validator
- satisfy the configured bracket-token length range
- satisfy the configured depth range
- be unique within the generated corpus
- have deterministic metadata and a stable content-derived ID

The generator must report when a requested stratum is impossible or exhausted rather than silently returning fewer examples.

### FR-2: Minimal invalid-pair generation

The initial required corruption family is **closing-order corruption**. It changes the order or placement of closing tokens while preserving:

- total sequence length
- the count of each bracket token
- the opening-token subsequence when the selected corruption permits it

Every proposed corruption must be revalidated. Candidates that remain valid, duplicate another example, or violate the configured matching constraints must be rejected and resampled deterministically.

PRD 003 extends the implemented catalog with mismatched-close,
premature-close, and unclosed-string constructions while retaining
closing-order corruption as the strongest count-matched control.

Each family must document which surface statistics it preserves. Corruption types must never be inferred only from the validator error; generation provenance and observed error are separate fields.

### FR-3: Prefix-target materialization

For every record, store symbolic prefix information produced by PRD 001:

- current depth
- whether the prefix remains valid
- legal next bracket tokens
- whether EOS is legal

For invalid examples, targets after the first invalid prefix must be empty and marked non-extendable.

This data is included to preserve future next-token flexibility; it does not commit the project to that objective.

### FR-4: Stratification metadata

The pipeline must allow sampling and reporting by:

- validity
- bracket-token length
- reference maximum depth
- observed maximum depth
- corruption type
- first-error position
- bracket-type composition

It must emit counts for every populated stratum.

### FR-5: Split assignment and leakage prevention

Split assignment must occur at `pair_id` group level. A valid example and all of its corruptions must remain in the same split.

The project split vocabulary, extended by PRD 003, is:

- `base_train`
- `adaptation`
- `validation`
- `test_in_distribution`
- `test_depth_generalization`
- `test_length_generalization`
- `test_depth_and_length_generalization`

Exact boundaries remain configuration, not hard-coded logic. The default uses
reference depths 1-4 for initial training/adaptation and depths 5-8 for
depth-generalization testing. Initial training and adaptation examples are
separate pair groups.

The generator must detect:

- identical sequence leakage across splits
- pair-group leakage across splits
- duplicate records
- contradictory labels for the same symbolic sequence

### FR-6: Reproducibility manifest

Each generated dataset version must include:

- schema version
- complete generator configuration
- random seed
- source-code commit when available
- generation timestamp
- record counts by split and stratum
- cryptographic checksum of each output file
- rejected-candidate counts by reason

Given the same code version and configuration, record content and ordering must be reproducible.

## Architecture and objective neutrality

The saved corpus contains symbolic sequences and annotations, not model-ready tensors.

A separate future adapter may transform the same records into:

- sequence plus binary label for an RNN acceptor
- sequence plus binary label for a Transformer acceptor
- shifted prefix/target examples for an RNN language model
- shifted prefix/target examples for a Transformer language model

No architecture name may appear in the core generation API, schema, or split logic.

## Implemented layout

```text
src/dyck/
  generation.py
  corruptions.py
  dataset_schema.py
  splits.py
  cli.py
tests/
  test_generation.py
  test_corruptions.py
  test_splits.py
data/
  README.md
  fixtures/tiny/
```

Generated datasets should not automatically be committed if they are large. Small fixtures and manifests should be version controlled.

## Acceptance criteria

- [x] Every valid record passes PRD 001 validation.
- [x] Every invalid record fails PRD 001 validation.
- [x] Every matched pair satisfies the preservation guarantees declared for its corruption type.
- [x] Valid and invalid partners share length, token counts, `pair_id`, and `reference_depth` for the required closing-order corruption.
- [x] No sequence, example ID, or pair group leaks across splits.
- [x] Requested depth/length strata are either populated as configured or reported as impossible/exhausted.
- [x] Prefix targets exactly match fresh PRD 001 analysis.
- [x] Re-running with the same seed/configuration produces byte-identical JSONL content and manifest statistics, excluding a separately stored timestamp if necessary.
- [x] Changing the seed changes sampled examples while preserving schema and constraints.
- [x] The output can be read without installing an ML framework.

## Required dataset quality report

Every generation run must produce a compact report containing:

- examples and pairs per split
- valid/invalid balance
- length distribution
- reference-depth distribution
- corruption-type distribution
- first-error-position distribution
- bracket-type composition
- rejection counts
- duplicate and leakage check results

This report describes the dataset only. It is not the model-evaluation plan.

## Risks and mitigations

- **Corruptions accidentally remain valid:** Validate every candidate and reject valid outputs.
- **Models exploit superficial cues:** Preserve length and token counts and report other distribution differences.
- **Depth is confounded with length:** Generate overlapping length strata where feasible and store both fields explicitly.
- **Invalid examples have ambiguous depth:** Use `reference_depth` from the valid source alongside observed depth.
- **Future task choice invalidates the corpus:** Store both sequence labels and prefix targets.
- **Split leakage through matched pairs:** Assign splits only after grouping by `pair_id`.
- **Sampling bias is hidden:** Version generator configuration and publish stratum counts.

## Deliverables

- [x] Configurable generation library.
- [x] Minimal-pair corruption library.
- [x] Versioned JSONL schema and reader.
- [x] Deterministic split builder.
- [x] Command-line generation entry point.
- [x] Automated integrity tests.
- [x] Reproducibility manifest and dataset quality report.
- [x] Small checked-in fixture dataset for tests and documentation.

## Implemented sequence

1. Finalize the record schema against PRD 001 result types.
2. Implement valid-string enumeration for small bounds.
3. Add seeded constrained sampling.
4. Implement and validate the controlled corruption catalog.
5. Add prefix-target materialization.
6. Implement pair-level split assignment.
7. Add leakage and duplication audits.
8. Emit manifests and quality reports.
9. Create small fixtures and end-to-end tests.

## Open decisions intentionally deferred

- RNN versus Transformer.
- Acceptor versus next-token objective.
- Model-specific use of canonical vocabulary IDs, padding, batching, and masking.
- Final task-specific training view derived from the frozen master corpus.
- Final task-specific class ratio.
- Final evaluation metrics and statistical tests.
- Whether later experiments train only on valid sequences or on both classes.

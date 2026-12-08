# PRD 003: Pre-Decision Experiment Foundation

## Status

Implemented and verified. **Completion: 100% of the decision-independent scope.**

The remaining model adapter, loss, metric, and information-budget choices are
explicitly decision-dependent non-goals rather than incomplete requirements.

### Implementation evidence

| Scope | Implementation | Verification |
| --- | --- | --- |
| Canonical vocabulary and encoding | `src/dyck/vocabulary.py` | stable-ID, round-trip, and misuse tests |
| Base/adaptation/validation/test separation | `src/dyck/splits.py` | deterministic split and leakage tests |
| Enforced stage visibility | `src/dyck/protocol.py` | allowed/forbidden access tests |
| Exact stratum quotas and overrides | generation/config schema | exact quota and exhaustion tests |
| Four controlled corruption families | `src/dyck/corruptions.py` | invalidity and preservation-property tests |
| Matched-depth reporting | `src/dyck/io.py` | in-range versus length-OOD reporting test |
| Run-record schema | `src/dyck/protocol.py` | validation and serialization tests |
| Frozen master corpus | `configs/master_dataset_v1.json`, `data/master/v1/` | checksum, quota, and integrity verifier |
| Packaging and documentation | README and package metadata | isolated install and CLI checks |

## Purpose

Complete every experiment component that can be fixed before choosing the target
architecture (RNN or Transformer) and objective (acceptor or next-token
prediction). The result must be one frozen symbolic master corpus and one shared
protocol that either model path can consume without changing the underlying
examples or held-out boundaries.

## Why this is separate from PRDs 001 and 002

PRD 001 defines the language. PRD 002 implements general dataset generation.
This PRD turns those reusable tools into a project-level experimental contract:
stable token IDs, explicit adaptation data, exact quotas, broader controlled
corruptions, visibility rules, matched subsets, logging requirements, and a
versioned master dataset.

It does not choose the model, loss, output head, or primary metric.

## Goals

- Freeze a canonical symbolic vocabulary and integer mapping.
- Separate initial training, adaptation, validation, and sealed testing data.
- Generate exact valid-pair quotas across feasible depth/length strata.
- Provide multiple labeled invalid-string families with documented controls.
- Guarantee pair-level grouping and architecture-neutral annotations.
- Report where depth comparisons are length matched.
- Encode what each experimental stage may access.
- Define a common run-log schema for future model conditions.
- Generate and check in a reproducible master dataset and manifest.

## Non-goals

- Choosing RNN versus Transformer.
- Choosing acceptor versus next-token prediction.
- Implementing batching, padding masks, pooling, or causal attention.
- Choosing the loss, threshold, sequence score, or primary metric.
- Training a target model or calling an editing LLM.
- Fixing the final adaptation-call budget before the task unit is known.

## FR-1: Canonical vocabulary

Define the following stable mapping:

| Token | ID | Role |
| --- | ---: | --- |
| `<pad>` | 0 | batch padding only |
| `<bos>` | 1 | optional sequence start |
| `<eos>` | 2 | sequence termination |
| `(` | 3 | type-1 open |
| `)` | 4 | type-1 close |
| `[` | 5 | type-2 open |
| `]` | 6 | type-2 close |

Provide pure-Python encode/decode functions with optional BOS/EOS insertion,
padding, validation, and round-trip tests. PAD and BOS are model-interface tokens
and must not be accepted as Dyck grammar symbols.

## FR-2: Project split vocabulary and visibility

Use these pair-level splits:

- `base_train`: initial target-model training only.
- `adaptation`: the only examples available to conventional fine-tuning and the
  editing LLM during adaptation.
- `validation`: model selection, early stopping, and threshold calibration after
  the task is chosen.
- `test_in_distribution`: sealed final test within training bounds.
- `test_depth_generalization`: sealed deeper-structure test.
- `test_length_generalization`: sealed longer-sequence test.
- `test_depth_and_length_generalization`: sealed combined test.

All records sharing a `pair_id` must remain together. Code must reject an
attempt to access a split from an unauthorized experimental stage.

## FR-3: Exact depth/length quotas

Add an optional `valid_per_stratum` configuration. When set, generation must
produce exactly that many valid base sequences for every feasible
`(reference_depth, length)` pair in the configured ranges.

A stratum is feasible when:

- length is even;
- `2 * depth <= length`; and
- depth and length fall within their configured ranges.

Generation must fail explicitly if an exact quota cannot be filled. The quality
report must show requested and observed counts for every stratum.

## FR-4: Controlled corruption catalog

Support the following optional invalid-example families:

| Corruption | Construction intent | Length | Token counts | Opening subsequence |
| --- | --- | --- | --- | --- |
| `closing_order` | swap differently typed closing brackets | preserved | preserved | preserved |
| `mismatched_close` | flip one closing-bracket type | preserved | not preserved | preserved |
| `premature_close` | move a closing token to the first position | preserved | preserved | not preserved |
| `unclosed` | replace the final close with its matching opener | preserved | not preserved | not preserved |

Every candidate must be checked by PRD 001 and must actually be invalid. Each
record must contain the corruption family and its declared preservation
properties. Quotas must be configurable per enabled corruption family.

## FR-5: Matched-comparison reporting

The master generator must cover overlapping lengths across training depths and
depth-generalization depths wherever mathematically possible. The quality
report must list, for each length:

- number of valid pairs at training depths;
- number at generalization depths; and
- whether a depth comparison at that length is available.

Length-generalization splits intentionally have no in-range length match and
must be reported separately rather than mixed into the depth comparison.

## FR-6: Architecture-neutral master records

Master records must retain:

- symbolic tokens and stable IDs;
- sequence validity;
- length and observed/reference depth;
- pair and source-valid IDs;
- corruption type and preservation properties;
- first error and prefix legality annotations;
- split and generation-configuration IDs.

Future adapters may derive classifier examples or shifted next-token examples,
but may not modify master records or split assignments.

## FR-7: Run logging schema

Define a model-independent run record containing:

- run ID and timestamp;
- condition (`baseline`, `fine_tuned`, or `weight_edited`);
- seed;
- target architecture and objective placeholders;
- source and output checkpoint IDs;
- dataset-manifest checksum;
- visible splits;
- configuration and command;
- editing provider/model, prompt, response, token, cost, runtime, and parameter
  change fields when applicable;
- artifact paths and free-form notes.

Required fields must be validated before a run record is serialized.

## FR-8: Frozen master dataset

Add a versioned master configuration and generate `data/master/v1/` containing:

- `records.jsonl`;
- `config.json`;
- `quality_report.json`; and
- `manifest.json`.

The initial master configuration must cover:

- lengths 4-24;
- reference depths 1-8;
- exact quotas across all feasible depth/length strata;
- all four corruption families;
- initial-training depths 1-4;
- depth-generalization depths 5-8;
- initial-training lengths through 16; and
- length-generalization lengths 18-24.

The manifest must record the exact source commit and checksums. Large derived
model-specific tensors remain untracked.

## Implementation plan

### Phase 1: Contracts

1. Add vocabulary constants and encode/decode helpers.
2. Extend split configuration with a dedicated adaptation fraction.
3. Add a checked experimental-stage visibility policy.
4. Add a serializable run-log type.

### Phase 2: Generator controls

1. Add exact depth/length stratum quotas.
2. Implement and document the corruption registry.
3. Store preservation properties in each record.
4. Expand the quality report with quota and matched-length sections.

### Phase 3: Interfaces and artifacts

1. Add configuration-file loading to the CLI.
2. Write the versioned master configuration.
3. Generate the master dataset.
4. Verify checksums, visibility boundaries, quotas, and leakage.

### Phase 4: Verification and documentation

1. Add unit tests for vocabulary, corruptions, quota enforcement, access policy,
   and run-log validation.
2. Run the complete test suite and isolated package-install check.
3. Update the README with master-data generation and split semantics.
4. Mark this PRD complete only after the frozen artifact passes every audit.

## Acceptance criteria

- [x] Canonical IDs round-trip and reject invalid/padding misuse.
- [x] Every pair stays in one split.
- [x] Adaptation records are distinct from base training and all sealed tests.
- [x] Every feasible configured depth/length stratum exactly meets its quota.
- [x] Every enabled corruption meets its declared preservation properties and is
  rejected by the canonical validator.
- [x] Depth-generalization length matches are explicitly reported.
- [x] Unauthorized split access raises an error.
- [x] Run logs validate and serialize without an ML dependency.
- [x] Repeated generation is deterministic for the same configuration and commit.
- [x] The frozen master manifest passes checksum and integrity verification.
- [x] The complete repository test suite and isolated install check pass.

## Decisions intentionally deferred

- Target architecture and exact model size.
- Acceptor versus next-token objective.
- Model adapter, loss, pooling, and attention mask.
- Primary metric and statistical test.
- Final number of model seeds and editing attempts.
- Exact equality rule for fine-tuning versus editing information budgets.

# PRD 001: Dyck-2 Formal-Language Foundation

## Status

Implemented and verified. **Completion: 100% of this PRD's scoped requirements.**

This language foundation is submission-ready. Model training, weight editing,
and evaluation remain deliberately outside this PRD rather than unfinished work.

### Implementation evidence

| Scope | Implementation | Verification |
| --- | --- | --- |
| Complete validation and all required error types | `src/dyck/language.py` | `tests/test_language_examples.py` |
| Prefix analysis and legal-next-token sets | `src/dyck/language.py` | example and invalid-prefix tests |
| Immutable public result types | `src/dyck/types.py` | full test-suite use and equality checks |
| Structural summaries and token counts | `src/dyck/language.py` | summary tests |
| Independent exhaustive validation | enumeration plus reference checker | `tests/test_language_properties.py` |
| ML-framework independence and public documentation | packaging metadata, `README.md` | isolated install and standard-library-only test run |
| Stable model-interface vocabulary | `src/dyck/vocabulary.py` (PRD 003) | round-trip and misuse tests |

## Purpose

Create a small, deterministic, model-independent implementation of bounded Dyck-2. This package will be the source of truth for deciding whether a sequence is valid and for describing its structural properties.

The package must support future experiments using either an RNN or a Transformer. It must not import or depend on a machine-learning framework.

## Problem statement

The project needs one formal definition of the task before datasets or models are built. If generation, training, and analysis use separate interpretations of validity, experimental results will not be trustworthy.

The unresolved model architecture and learning objective must not affect this definition.

## Goals

- Define the Dyck-2 alphabet, grammar, and end-of-sequence convention.
- Validate complete sequences with a deterministic stack algorithm.
- Analyze sequence length, maximum nesting depth, and prefix behavior.
- Identify the first structural error in an invalid sequence.
- Return legal next tokens for any valid prefix so the same language package can later support next-token experiments.
- Provide exhaustive unit tests for small bounded cases and targeted edge cases.

## Non-goals

- Choosing between an RNN and a Transformer.
- Choosing between acceptor classification and next-token prediction.
- Token IDs, embeddings, padding, batching, or tensor formats.
- Training, model evaluation, weight editing, or API integration.
- Defining the final experimental metrics.

## Canonical language definition

### Alphabet

The initial human-readable tokens are:

| Role | Token |
| --- | --- |
| Type 1 open | `(` |
| Type 1 close | `)` |
| Type 2 open | `[` |
| Type 2 close | `]` |
| End of sequence | `<eos>` |

The language layer operates on symbolic tokens. A later model adapter may map these symbols to integer IDs.

### Valid sequence

A complete sequence is valid when:

1. Every closing token matches the most recent unmatched opening token.
2. No prefix contains a closing token when the stack is empty.
3. The stack is empty when `<eos>` is reached.
4. `<eos>` occurs exactly once and only at the end, when explicit end tokens are enabled.

The empty bracket sequence is grammatically valid, but dataset policy may exclude it. That is a dataset decision rather than a grammar decision.

### Bounded depth

The validator must accept an optional `max_allowed_depth`. With no bound, it checks ordinary Dyck-2 validity. With a bound, crossing that depth produces a distinct `depth_exceeded` result.

This separates grammatical validity from experimental depth restrictions such as training on depths 1-4 and testing on depths 5-8.

## Functional requirements

### FR-1: Complete-sequence validation

Provide a pure function conceptually equivalent to:

```python
validate(tokens, *, max_allowed_depth=None, require_eos=False) -> ValidationResult
```

`ValidationResult` must contain:

- `is_valid: bool`
- `error_type: str | None`
- `first_error_index: int | None`
- `max_depth_reached: int`
- `final_stack: tuple[str, ...]`
- `consumed_token_count: int`

Required error types:

- `unexpected_close`
- `mismatched_close`
- `unclosed_open`
- `depth_exceeded`
- `early_eos`
- `token_after_eos`
- `missing_eos`
- `unknown_token`

### FR-2: Prefix analysis

Provide a function that analyzes every prefix of a sequence and records:

- prefix index
- current depth
- whether the prefix remains extendable to a valid Dyck-2 sequence
- legal next bracket tokens
- whether `<eos>` is currently legal
- first error, if one has already occurred

Once a prefix is structurally invalid, it remains invalid. Legal-next-token output after the first error must be empty rather than inventing a recovery grammar.

### FR-3: Legal-next-token calculation

For a valid prefix:

- Either opening token is legal if the optional depth bound has not been reached.
- A closing token is legal only when it matches the top of the stack.
- `<eos>` is legal only when the stack is empty.

The returned order must be deterministic.

### FR-4: Structural summary

Provide a summary function conceptually equivalent to:

```python
summarize(tokens) -> SequenceSummary
```

It must report at least:

- bracket-token length, excluding `<eos>`
- maximum observed depth
- final depth
- counts by token type
- validity and first-error metadata

For invalid strings, `max_depth_reached` describes the observed prefixes before or at the first error; it must not be presented as the intended depth of the corresponding valid example.

## Architecture-neutral contract

The public API must use ordinary Python values and immutable result objects. It must not return PyTorch, TensorFlow, JAX, or NumPy-specific objects.

Both future paths consume the same outputs:

- An acceptor can use `is_valid` as a sequence label.
- A next-token model can use the prefix-level legal-token sets.
- Either an RNN or Transformer can apply its own token-ID and batching adapter outside this package.

## Implemented layout

```text
src/dyck/
  __init__.py
  language.py
  types.py
tests/
  test_language_examples.py
  test_language_properties.py
```

Language logic and future model code remain separated.

## Acceptance criteria

- [x] All documented valid examples are accepted.
- [x] All documented error types have a targeted test.
- [x] Exhaustive enumeration for short sequences agrees with an independent reference check.
- [x] Valid-prefix legal-token sets are correct at empty, nested, balanced, and maximum-depth states.
- [x] Adding or removing an optional depth bound changes only depth-policy results, not basic bracket matching.
- [x] Repeated calls with identical inputs return identical immutable results.
- [x] The package installs and runs without an ML framework.

## Test cases that must be included

| Sequence | Expected result |
| --- | --- |
| empty sequence | valid |
| `()` | valid |
| `[]` | valid |
| `([])` | valid |
| `[()]` | valid |
| `([)]` | mismatched close |
| `)(` | unexpected close |
| `((` | unclosed open |
| `()[]` | valid |
| `(<eos>)` | token after/around EOS error according to explicit tokenization |

Tests must also cover unknown tokens and configurable depth limits.

## Risks and mitigations

- **EOS ambiguity:** Keep EOS handling configurable and explicitly tested.
- **Training-bound leakage:** Distinguish grammatical validity from an experimental maximum-depth policy.
- **Model coupling:** Reject ML-framework types from the public language API.
- **Invalid-depth ambiguity:** Store the paired valid example's intended depth separately in the dataset layer.

## Deliverables

- [x] Formal-language module.
- [x] Typed result structures.
- [x] Unit and property tests.
- [x] A short grammar/API section in the repository README.

## Implemented sequence

1. Define tokens and result types.
2. Implement complete-sequence validation.
3. Implement prefix and legal-next-token analysis.
4. Add example-based tests.
5. Add exhaustive/property tests for short sequences.
6. Document the public contract.

## Open decisions intentionally deferred

- RNN versus Transformer.
- Acceptor versus next-token objective.
- Model-specific use of the canonical PRD 003 vocabulary, padding, and beginning-of-sequence token.
- Dataset size, sampling distribution, and class balance.
- Evaluation thresholds and metrics.

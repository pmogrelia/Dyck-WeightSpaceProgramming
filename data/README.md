# Data directory

`fixtures/` contains a tiny deterministic corpus used as a human-readable schema
example. `master/v1/` is the frozen architecture-neutral corpus used as the
source for later task adapters. Other generated datasets should be placed under
`generated/` and are ignored by Git by default.

Every generated dataset directory must contain `records.jsonl`, `config.json`,
`quality_report.json`, and `manifest.json`. Do not edit generated records by
hand; change the versioned configuration and regenerate them.

## Frozen v1 handoff

Use [records.jsonl](master/v1/records.jsonl) as the source for the binary LSTM
acceptor and analysis. The [manifest](master/v1/manifest.json) records file
checksums, and the [quality report](master/v1/quality_report.json) contains the
integrity checks and coverage counts. The generation settings are in
[master_dataset_v1.json](../configs/master_dataset_v1.json).

Each JSONL line represents one sequence. Use `example_id` to identify a record
and `pair_id` to join a valid sequence to its four variants. Each variant also
stores `source_valid_id`. The fields `tokens`, `is_valid`, and `split` define
the model input, binary label, and data partition. Use `length`,
`reference_depth`, and `corruption_type` for analysis. Reference depth is the
maximum nesting depth of the valid source, shared by all five group members.

For training and evaluation, use `dyck.acceptor.load_acceptor_examples` with
the corresponding stage and split. It encodes tokens as IDs, maps validity to
1 or 0, and retains the example ID, pair ID, and split. Feed the model the
token IDs and use the label as the training target. See the
[model handoff](../MODEL_HANDOFF.md) for an example.

## Agreed matched-pair evaluation

Join predictions to the frozen records by `example_id`, then use `pair_id` to
match each valid source to its four invalid variants. Each group contributes
one comparison per `corruption_type`. Set and record the decision threshold
using validation before scoring any held-out test split.

A comparison is correct only when the model accepts the valid source and
rejects the matched invalid variant. For example, accepting both `([])` and
`([)]` gets one of the two individual predictions right and scores zero for
the closing-order comparison.

For each test split and corruption type, report the number of correct
comparisons divided by the number of comparisons. For each test split, also
report balanced accuracy across individual strings, calculated as the mean
of valid recall and invalid recall. The counts table below gives the expected
denominator per corruption type in the Groups column.

## Paper draft — Dataset

Dyck-2 consists of well-formed sequences over two bracket types, parentheses
and square brackets. A closing bracket must match the most recent unmatched
opening bracket, and all opening brackets must be matched by the end of the
sequence. We generated 520 valid sequences at even lengths 4–24 and maximum
nesting depths 1–8 using seed 167. We targeted eight valid sequences per
feasible depth–length combination, with four smaller quotas at short lengths.

For each valid sequence we generated four invalid variants of the same length.
Closing-order swaps two differently typed closing brackets. Premature-close
moves a closing bracket to the start. Both preserve the count of each bracket
token. Mismatched-close changes the type of one closer, and unclosed replaces
the last closer with its opening counterpart. For example, the base-training
sequence `([])` has variants `([)]`, `)([]`, `([]]`, and `([](` in the
same order as the four operations above. The resulting corpus contains 520
valid and 2,080 invalid examples, a 1:4 class ratio in every split.

We kept each valid source and its four variants together. We assigned groups
with reference depth 1–4 and length 4–16 by deterministic hash to base
training, adaptation, validation, or in-distribution testing, using target
fractions of 65%, 15%, 10%, and 10%. Base training fits the starting model,
adaptation supplies examples for fine-tuning and weight editing, and validation
supports model selection and threshold calibration. We reserved depths 5–8,
lengths 18–24, and their intersection for depth-only, length-only, and combined
generalization tests, respectively, with each single-axis test staying within
the training range on the other axis. All test splits are reserved for final
evaluation. The integrity audit found no duplicate sequences, contradictory
labels, or groups spanning multiple splits.

Each depth column counts groups at that reference depth. Multiply a cell by
five to obtain the example count at that depth.

| Split | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Groups | Examples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base training | 33 | 37 | 30 | 23 | 0 | 0 | 0 | 0 | 123 | 615 |
| Adaptation | 9 | 2 | 8 | 8 | 0 | 0 | 0 | 0 | 27 | 135 |
| Validation | 2 | 8 | 5 | 5 | 0 | 0 | 0 | 0 | 20 | 100 |
| In-distribution test | 4 | 3 | 3 | 4 | 0 | 0 | 0 | 0 | 14 | 70 |
| Depth-only test | 0 | 0 | 0 | 0 | 32 | 24 | 16 | 8 | 80 | 400 |
| Length-only test | 32 | 32 | 32 | 32 | 0 | 0 | 0 | 0 | 128 | 640 |
| Depth-and-length test | 0 | 0 | 0 | 0 | 32 | 32 | 32 | 32 | 128 | 640 |
| Total | 80 | 82 | 78 | 72 | 64 | 56 | 48 | 40 | 520 | 2,600 |

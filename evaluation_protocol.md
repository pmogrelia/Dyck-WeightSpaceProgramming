# Evaluation Protocol (Track 4)

**Status:** draft, version 1. 

## 1. Purpose

This document fixes how every condition is scored and reported. Anyone should be able to reproduce every number in the paper from it, the
repository, and the saved checkpoints.

It does not change the dataset, model, training, or editing protocols. Those are
covered by `MODEL_HANDOFF.md`, `HARNESS_GUIDE.md`, and the dataset manifests.

## 2. Conditions

### Model conditions

| Condition | Produced by | Source |
| --- | --- | --- |
| `baseline` | Track 2 initial training on `base_train` | trained from scratch |
| `fine_tuned` | `scripts/lstm_fine_tune.py` on `adaptation` | `baseline` checkpoint |
| `wsp_one_shot` | `dyck-wsp one-shot` | `baseline` checkpoint |
| `wsp_tool_assisted` | `dyck-wsp tool-assisted` | `baseline` checkpoint |

In run records, both WSP conditions use `condition = "weight_edited"`. The
evaluator tells them apart by the harness mode recorded in the run directory.

All model conditions use `LSTMAcceptor` with the frozen
`lstm_acceptor_hewitt2020_v1` configuration (2,163 trainable parameters).

**Shared-source requirement.** For each seed, the evaluator reads the
`source_checkpoint_sha256` of every adapted checkpoint and refuses to score it
unless it equals the SHA-256 of that seed's `baseline` checkpoint.

### Reference baselines

These are scored on the same splits with the same metrics. They need no
training.

| Name | Rule |
| --- | --- |
| `majority` | Always predict invalid. |
| `random` | Predict valid with probability 0.2 (the base rate), seeded with 167. |
| `shallow_rule` | Predict valid if and only if `count("(") == count(")")`, `count("[") == count("]")`, the first token is an opener, and the last token is a closer. |
| `oracle` | `dyck.language.validate`. Must score 100% on every metric; otherwise the evaluator has a bug. |

`shallow_rule` uses no stack. On `validation` it classifies valid strings and
the `mismatched_close`, `premature_close`, and `unclosed` families perfectly,
and every `closing_order` example wrongly. It therefore shows how much of a
score is reachable without tracking nesting.

## 3. Data

**Dataset:** `data/master/v1`.
**Manifest SHA-256:** `72180ab8110ad7125636f0b542425b81dda5c49a47b7c5b515dceac29eae051b`.
The evaluator refuses to run if `verify_dataset_directory` fails or the
manifest hash differs from this value or from the checkpoint metadata.

Each pair group contains exactly one valid string and one string from each of
the four corruption families (5 examples). Every split has a 1:4 valid:invalid
ratio.

| Split | Depth | Length | Pair groups | Examples | Valid |
| --- | --- | --- | ---: | ---: | ---: |
| `test_in_distribution` | 1–4 | 6–16 | 14 | 70 | 14 |
| `test_depth_generalization` | 5–8 | 10–16 | 80 | 400 | 80 |
| `test_length_generalization` | 1–4 | 18–24 | 128 | 640 | 128 |
| `test_depth_and_length_generalization` | 5–8 | 18–24 | 128 | 640 | 128 |

For context only (not reported as results): `base_train` 123 groups,
`adaptation` 27, `validation` 20.

### Access rules

- Sealed splits are loaded only through `load_acceptor_examples(..., stage="final_evaluation")`.
- Sealed splits are scored only after the checkpoint being scored is final.
  Training, fine-tuning, editing, and attempt selection are complete.
- Each final checkpoint is scored once. If a scoring bug is found, the fix and
  the rerun are recorded in the changelog, and every condition is rerun.
- Before the freeze, the evaluator is developed and tested only on `validation`,
  the `oracle`, and synthetic fixtures (`data/fixtures/tiny`).

## 4. Decision rule

The model returns one logit per string. Let p = sigmoid(logit).

- Predict **valid** when p ≥ τ, otherwise **invalid**.
- **τ = 0.5, fixed for all conditions.** *(Pending group approval. The
  alternative is to calibrate τ per condition by maximizing `validation`
  balanced accuracy over a fixed grid {0.05, 0.10, …, 0.95}, with ties broken
  toward 0.5. Fixed 0.5 is proposed because it adds no tuning step, and
  `pos_weight` already corrects for the class ratio during training.)*
- AUROC is also reported (Section 5), so conclusions do not depend entirely on τ.

## 5. Metrics

All metrics are computed for each split separately. Results from different
splits are never pooled.

### Primary

1. **Balanced accuracy:** (valid recall + invalid recall) / 2.
2. **`closing_order` accuracy:** the fraction of `closing_order` examples
   predicted invalid. This is the main measure of nesting knowledge, because
   `shallow_rule` solves every other family without a stack (Section 2).

### Secondary

3. **Per-family accuracy** for `valid` (= valid recall), `closing_order`,
   `mismatched_close`, `premature_close`, and `unclosed`.
4. **Pair-group accuracy:** the fraction of pair groups in which all 5 examples
   are classified correctly.
5. **Accuracy.** Reported but not headlined, because "always invalid" scores 80%.
6. **AUROC** of p against the label (threshold-free).

### Breakdowns

The primary metrics are also reported by `reference_depth` and by `length`
within each split. Cells with fewer than 10 pair groups are marked as
low-count in tables and figures.

### Taken from Track 3 run records (not computed by Track 4)

For WSP conditions: changed-parameter count and fraction, L2 and max-absolute
change, input/output tokens, cost (USD), wall-clock time, feedback passes used
(tool-assisted only), and whether the attempt produced a valid edit.

## 6. Seeds, attempts, and uncertainty

### Seeds

- **Number of seeds:** 3 (167, 168, 169). *(We can decide this a bit later?? but for now)*
- A seed fixes base-training initialization and shuffling, the fine-tuning
  shuffle, and the source checkpoint for that seed's WSP attempts.

### WSP attempts

- **Attempts per seed and mode:** *pending.*
- **Reported attempt:** *pending.* Proposed: report **every** attempt, and
  summarize with the mean over attempts. Selecting the best attempt using
  `adaptation` diagnostics is allowed only if the rule is written here before
  the freeze. Selecting with `validation` or test results is not allowed.
- **Failed attempts:** an attempt that produces no valid edit is scored as its
  unmodified source checkpoint, and it counts as a failure in the reliability
  and cost summary. It is not dropped.

### Uncertainty

- Report the value for each seed, plus the mean and min–max across seeds.
- Within each split, compute 95% percentile-bootstrap confidence intervals by
  resampling **pair groups**, not individual examples, because the 5 examples
  in a group share a source string. Use 10,000 resamples and bootstrap seed 167.
- **Paired differences** between two conditions use the same resampled pair
  groups for both conditions in each bootstrap draw.
- `test_in_distribution` has only 14 pair groups (14 `closing_order`
  examples), so one error moves `closing_order` accuracy by about 7 points.
  Differences on this split are described as weak evidence.

## 7. Claims

Decided in advance:

- **Improvement:** condition A improves on condition B on a split and metric if
  the mean paired difference across seeds is positive **and** the 95% bootstrap
  CI of the pooled paired difference excludes 0.
- **No difference:** the CI includes 0. Do not describe this as "comparable"
  unless the CI lies within ±2 percentage points.
- **Harm:** the same as improvement, in the negative direction. The paper
  reports harm explicitly.
- No p-value hunting, no reporting the best seed alone, and no adding metrics
  or splits after seeing results. Anything outside this list is labelled
  *exploratory* in the paper.

## 8. Commands and outputs

Implemented in `src/dyck/evaluation.py` and `src/dyck/aggregation.py`, with
`scripts/evaluate.py` and `scripts/aggregate_results.py` as entry points.
Aggregation needs `pip install -e '.[analysis]'` (NumPy; matplotlib for figures).

Each `evaluate.py` call scores one condition and, by default, all four sealed
splits. It refuses to run if the dataset hash differs from Section 3, if an
adapted checkpoint does not descend from the given baseline, or if the output
directory already exists.

```bash
# Baseline
PYTHONPATH=src python3 scripts/evaluate.py --condition baseline --seed 167 \
  --checkpoint artifacts/checkpoints/lstm_seed167_baseline.pt \
  --output-dir results/v1/baseline_seed167

# Fine-tuned (lineage checked against the baseline)
PYTHONPATH=src python3 scripts/evaluate.py --condition fine_tuned --seed 167 \
  --checkpoint artifacts/fine_tuning/seed167/fine_tuned.pt \
  --baseline-checkpoint artifacts/checkpoints/lstm_seed167_baseline.pt \
  --output-dir results/v1/fine_tuned_seed167

# WSP: pass the dyck-wsp run directory. A failed run is scored as the
# baseline and marked edit_failed
PYTHONPATH=src python3 scripts/evaluate.py --condition wsp_one_shot --seed 167 \
  --attempt attempt01 --wsp-run-dir artifacts/wsp/one_shot/seed167_attempt01 \
  --baseline-checkpoint artifacts/checkpoints/lstm_seed167_baseline.pt \
  --output-dir results/v1/wsp_one_shot_seed167_attempt01

# Reference baselines: majority, random, shallow_rule, oracle
PYTHONPATH=src python3 scripts/evaluate.py --reference shallow_rule \
  --output-dir results/v1/ref_shallow_rule

# Tables, CSVs, and figures from every output under results/v1
PYTHONPATH=src python3 scripts/aggregate_results.py results/v1 \
  --output-dir results/v1/summary
```

**Before the freeze**, add `--splits validation` to every `evaluate.py` call
for dry runs. That is the only non-sealed split the evaluator accepts.

Each `evaluate.py` output directory contains:

- `predictions.jsonl`: one row per example, with `example_id`, `pair_id`,
  `split`, `label`, `corruption_type`, `reference_depth`, `length`, `logit`,
  `probability_valid`, `prediction`, and `correct`.
- `metrics.json`: every metric in Section 5 for each split, with breakdowns.
- `provenance.json`: checkpoint SHA-256, source checkpoint SHA-256, dataset
  manifest SHA-256, git commit, τ, condition, seed, attempt ID, evaluator
  version, and UTC timestamp.

`aggregate_results.py` reads only these files, so every number in the paper is
traceable to a saved prediction file. It writes `summary.json` (everything),
`tables.md` (Tables 1–3), `main_table.csv`, `depth_curve.csv`,
`length_curve.csv`, and the two figures.

## 9. some sample tables and figures we can use in our paper

- **Table 1 (main):** rows are conditions (`baseline`, `fine_tuned`,
  `wsp_one_shot`, `wsp_tool_assisted`, `shallow_rule`, `majority`), and columns
  are the four test splits. Each cell shows balanced accuracy and
  `closing_order` accuracy as mean [95% CI].
- **Table 2:** paired differences against `baseline` for each adapted
  condition, with CIs.
- **Table 3:** WSP cost and edit size per mode (from Track 3 run records),
  including the failure rate.
- **Figure 1:** `closing_order` accuracy vs `reference_depth` (1–8), one line
  per condition, with the training depth range shaded. It uses only
  `test_in_distribution` and `test_depth_generalization`, which share lengths
  up to 16, so the curve is not confounded with length.
- **Figure 2:** per-family accuracy per condition, grouped bars, one panel per
  test split.
- **Appendix:** the full per-family, per-depth, and per-length tables, and
  AUROC.

## 10. Changelog if we need one.

| Date | Version | Change | Reason |
| --- | --- | --- | --- |
| 2026-12-09 | 0.1 | Initial draft | — |

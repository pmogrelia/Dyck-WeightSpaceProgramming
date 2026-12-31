# Evaluation protocol

The published comparison uses the frozen [V1 dataset](../data/master/v1/manifest.json),
the same four test splits for all scored checkpoints, and a decision threshold
of 0.5. The LSTM predicts valid when its sigmoid probability is at least 0.5.
The evaluator verifies the frozen dataset manifest, and it checks that each
adapted model descends from the supplied baseline checkpoint.

## Inputs and conditions

| Condition | Start | Evidence used to produce weights |
| --- | --- | --- |
| `baseline` | Randomly initialized LSTM | Labeled `base_train` strings |
| `fine_tuned` | Shared seed-167 checkpoint | Labeled `adaptation` strings |
| `bias_only` | Shared seed-167 checkpoint | Adaptation logits and labels |
| `wsp_one_shot` | Shared seed-167 checkpoint | Trained weights and adaptation diagnostics |
| `wsp_tool_assisted` / `wsp_tool_assisted_v3` | Shared seed-167 checkpoint | Trained weights and adaptation-only tools |
| `wsp_one_shot_scratch` | New parameter state | Grammar and architecture specifications |

The stack oracle uses the grammar validator. The bracket-count reference checks
that each opener and closer count matches, that the first token is an opener,
and that the last token is a closer. It reaches 87.50% balanced accuracy while
missing every closing-order swap. The evaluator also supports always-invalid and
seeded-random reference predictions.

## Test splits

Each group contains one valid sequence and four matched corruptions. The
[dataset guide](../data/README.md) documents the group construction. Training,
fine-tuning, and editing use their assigned splits. The evaluator loads test
strings for final evaluation of a completed model.

| Test split | Reference depth | Length | Groups | Strings |
| --- | --- | --- | ---: | ---: |
| In-distribution | 1–4 | 6–16 | 14 | 70 |
| Deeper | 5–8 | 10–16 | 80 | 400 |
| Longer | 1–4 | 18–24 | 128 | 640 |
| Deeper and longer | 5–8 | 18–24 | 128 | 640 |

## Metrics and uncertainty

- **Balanced accuracy** averages valid recall and invalid recall within each
  split. Ordinary accuracy can reach 80% by rejecting every string.
- **Closing-order rejection** is the fraction of strings corrupted by a
  closing-order swap that the model correctly rejects. Each group supplies
  one such example, so the group count is its denominator. On the
  in-distribution split, one error moves this metric by about 7.1 points.
- **Additional output** includes ordinary accuracy, class recalls, AUROC,
  family accuracy, accuracy by length and depth, and the fraction of groups
  with all five predictions correct.

The published [comparison CSV](../results/final_comparison/scores.csv) includes
95% percentile intervals for differences from the baseline. We used 10,000
bootstrap samples of whole groups with seed 167. Each paired comparison uses
the same sampled groups for both models. These intervals describe variation
across test groups for the observed checkpoints.

## Attempt coverage

The main table reports the completed seed-167 comparison. In scratch
generation, 167 labels the run. The successful scratch rows use two versions
of the prompt, documented in the [results guide](../results/final_comparison/README.md).
A scratch attempt without a checkpoint has no test score. Budget-exceeded
repair outputs scored offline for seeds 168 and 169 are marked exploratory
and listed separately from finalized repairs.
[Coverage and failed attempts](../results/repair_comparison/grok_seed_coverage.md)

## Code and output files

Run [the offline replay](../README.md#run-it) for the full
comparison. To score one saved model or reference manually, use
`python scripts/evaluate.py --help`. Each evaluation writes `metrics.json`,
`predictions.jsonl`, and `provenance.json`. Predictions can be joined to
dataset records by `example_id`, with `pair_id` identifying the matched group.

The [evaluator](../src/dyck/evaluation.py) implements scoring and lineage checks.
[Aggregation helpers](../src/dyck/aggregation.py) implement pair-group resampling.
For aggregation of a single attempt per named condition and seed, see
`python scripts/aggregate_results.py --help`. The published CSV keeps editors and
prompt versions as distinct rows even when their evaluator condition is shared.

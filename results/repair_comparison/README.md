# Grok and Astra repair results

Each seed-167 repair started from the same original trained LSTM. Scores are
balanced accuracy on the same V1 test splits.

| Condition | In-distribution | Deeper nesting | Longer strings | Deeper and longer |
|---|---:|---:|---:|---:|
| Original LSTM | 100.00% | 81.56% | 96.88% | 81.35% |
| One-shot and Tool-Assisted V1, both editors | 100.00% | 81.72% | 96.97% | 81.05% |
| Astra Tool-Assisted V3 | 100.00% | 80.31% | 96.78% | 80.76% |
| Grok Tool-Assisted V3 | 100.00% | 80.63% | 96.58% | 80.86% |

The four runs in the grouped row made identical test classifications and each
changed only the output bias. V3 required four traces and four candidate
evaluations. Astra and Grok chose to change two and three classifier weights
respectively. Both V3 runs scored lower than the original LSTM on the three
generalization splits.

[Grok per-seed scores and run coverage](grok_seed_coverage.md) ·
[V3 scores and diagnostic control as CSV](v3_editor_scores.csv) ·
[Full experiment status](../../EXPERIMENT_STATUS.md)

The exploratory one-shot edits for seeds 168 and 169 came from replies that
exceeded their token budgets. The coverage table labels them separately from
completed runs.

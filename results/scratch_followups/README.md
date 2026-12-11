# Scratch follow-ups

These runs used the original prompt. The
[final test comparison](../final_comparison/README.md) documents the
corrected prompt and follow-up results.

The original Grok model got 1,748 of 1,750 V1 test examples correct. Two later
Grok attempts produced no checkpoint. Astra produced a valid checkpoint and
rejected every test example, yielding 50% balanced accuracy.

![Balanced accuracy by test split for the gradient-trained LSTM, Grok scratch, and Astra scratch](balanced_accuracy.png)

| Test split | Gradient-trained LSTM | Grok scratch | Astra scratch |
|---|---:|---:|---:|
| In-distribution | 100.00% | 100.00% | 50.00% |
| Deeper nesting | 81.56% | 100.00% | 50.00% |
| Longer strings | 96.88% | 100.00% | 50.00% |
| Deeper and longer | 81.35% | 99.80% | 50.00% |

Scores are balanced accuracy, which gives valid and invalid strings equal
weight. Astra's valid-string recall was 0% and its invalid-string recall was
100% on each split. [Scores and recall as CSV](scores.csv)

## Attempt outcomes

| Attempt | Runtime | Outcome |
|---|---:|---|
| Grok seed 167 | 8m 35s | Generated and scored |
| Grok seed 168 | ~26m | Stream closed after the scoring limit, with no complete reply |
| Grok seed 169 | 17m 17s | Reply assigned conflicting values to five recurrent weight positions |
| Astra seed 167 | 2m 28s | Generated and scored |

The follow-ups ran sequentially. The scratch prompts supplied the same
2,163-parameter LSTM architecture and grammar rules. The seed labels identify
separate attempts. The two attempts that produced no checkpoint have no test
scores.

Both scored scratch programs can be replayed locally with the same
[offline instructions](../grok47_scratch_seed167/README.md#reproduce-the-scratch-scores-locally).
Use the [Grok weight program](../grok47_scratch_seed167/weight_program.json)
or the [Astra weight program](astra_weight_program.json) and a fresh output
directory for each replay.

# Dyck-2 test comparison

This comparison uses the same 1,750 held-out V1 examples and the same decision
threshold for every row. The seed-167 baseline, gradient fine-tuning, and
weight repairs share the exact same starting checkpoint. Scratch runs write
a new parameter state for the same 2,163-parameter LSTM architecture.

![Balanced accuracy and closing-order rejection by test split](test_comparison.png)

- [Scores and paired 95% bootstrap intervals](scores.csv)
- [Checkpoint, dataset, and run provenance](provenance.json)
- [Replay inputs and repair run metadata](replay_manifest.json)
- [Supplemental repair scores for seeds 168 and 169](supplemental_repair_scores.csv)
- [Repair results by editor and seed](../repair_comparison/README.md)
- [Original scratch results and attempt history](../scratch_followups/README.md)

## The comparison

Balanced accuracy (%) on the four held-out test splits.

| Condition | In-distribution | Deeper | Longer | Deeper and longer |
| --- | ---: | ---: | ---: | ---: |
| Stack oracle | 100.00 | 100.00 | 100.00 | 100.00 |
| Bracket-count rule | 87.50 | 87.50 | 87.50 | 87.50 |
| Trained LSTM | 100.00 | 81.56 | 96.88 | 81.35 |
| Gradient fine-tuning | 100.00 | 82.66 | 97.46 | 79.69 |
| One-shot and tool-assisted V1 repair (both editors) | 100.00 | 81.72 | 96.97 | 81.05 |
| Tool-assisted V3 repair (Grok) | 100.00 | 80.63 | 96.58 | 80.86 |
| Tool-assisted V3 repair (Astra) | 100.00 | 80.31 | 96.78 | 80.76 |
| Grok scratch (original prompt) | 100.00 | 100.00 | 100.00 | 99.80 |
| Astra scratch (original prompt) | 50.00 | 50.00 | 50.00 | 50.00 |
| Astra scratch (corrected prompt) | 99.11 | 92.34 | 99.51 | 96.09 |

The matched gradient fine-tune improved balanced accuracy on deeper-only and
longer-only strings and fell from 81.35% to 79.69% on the combined split. The
seed-167 one-shot and V1 repairs made the same predictions across both
editors. Their combined-split score was 81.05%. The V3 repairs also scored
slightly below the original baseline on that split.

Astra's corrected scratch run reached 96.09% balanced accuracy on the
combined split, with 68.75% closing-order rejection. It accepted every valid
test string. Its remaining errors were closing-order swaps. This distinction
matters because the bracket-count reference reaches 87.50% balanced accuracy
on every split while missing every closing-order swap.

## Prompt versions

The [original prompt](original_framed_prompt.txt) told the editor to expect
start and end tokens. The evaluator used bracket-only sequences. The
[corrected prompt](raw_brackets_prompt.txt) describes those actual inputs.
We preserve the original results and label each run by prompt version. The
correction was made after observing the original runs, so the corrected
runs are follow-up evidence on the same test set. No test examples or scores
were included in the corrected prompt. One-shot outputs can vary between
requests, and the bootstrap intervals capture test-set uncertainty for the
saved checkpoints.

## Reproduce the new results

The [offline replay](../../README.md#run-it) checks
all scores in the CSV. It applies the [six finalized repair edits](repair_edits/)
to the published baseline, rebuilds the scratch models from the archived
programs, and scores the trained, fine-tuned, and reference models. It
also checks the [bias-only comparison](bias_control/bias_only.pt.manifest.json)
against the four one-shot and V1 prediction sets. The supplemental CSV records
previously evaluated runs outside this seed-167 replay.

CSV scores and confidence bounds are fractions on a 0–1 scale. Difference
columns subtract the trained LSTM's score on the same split. The paired
intervals resample the original five-string groups. Each reference row
uses the same examples as the model rows.

From the repo root, install the PyTorch model extra and use fresh output
directories. These commands run locally with the saved weights.

```sh
python3 -m pip install -e '.[model]'

dyck-wsp-scratch artifacts/repro/astra-raw \
  --run-id astra-raw-replay --seed 167 --provider static --zero-default \
  --response-file results/final_comparison/astra_weight_program.json

python3 scripts/evaluate.py --condition wsp_one_shot_scratch \
  --wsp-run-dir artifacts/repro/astra-raw --seed 167 --attempt astra-raw-replay \
  --output-dir artifacts/repro/astra-raw-test

python3 scripts/evaluate.py --condition fine_tuned --seed 167 \
  --checkpoint results/final_comparison/fine_tuned/fine_tuned.pt \
  --baseline-checkpoint results/final_comparison/baseline/baseline.pt \
  --output-dir artifacts/repro/fine-tuned-test
```

The [matched fine-tuning log](fine_tuned/training_log.json) records the source
hash and hyperparameters. The [earlier gradient artifact](../gradient_fine_tuning_seed167/README.md)
records a different source checkpoint hash and stays in its original directory.

## Corrected Grok attempt

Grok 4.7 received the same corrected prompt text as Astra. The stream was
still producing reasoning events at the 20-minute budget, so we closed it.
It yielded no checkpoint to score. Grok's scored scratch result in the
CSV comes from the original prompt. [Attempt record](grok_scratch_attempt.json)

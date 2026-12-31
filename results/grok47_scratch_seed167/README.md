# Grok from scratch vs. gradient training

Both models use the same 2,163-parameter LSTM architecture and the same
1,750 V1 test examples. The seed-167 baseline used Adam and labeled training
strings. Grok 4.7 received the grammar rules and architecture and supplied
the full parameter state in one reply. It specified 269 nonzero values and
set the other entries to zero.

| Test split | Gradient-trained LSTM | Grok from scratch | Scratch correct |
|---|---:|---:|---:|
| In-distribution | 100.00% | 100.00% | 70 / 70 |
| Deeper nesting | 81.56% | 100.00% | 400 / 400 |
| Longer strings | 96.88% | 100.00% | 640 / 640 |
| Deeper and longer | 81.35% | 99.80% | 638 / 640 |

The score columns report balanced accuracy, the average of valid-string
recall and invalid-string recall. On the hardest split, the scratch model
misclassified one closing-order swap and one wrong-type closer. This is one
successful generation on a bounded benchmark. Earlier dense-output attempts
timed out, returned an HTTP 500, or were interrupted. The successful attempt
used a streamed response at low reasoning effort and took about 8 minutes
35 seconds. [Attempt history](../../docs/experiment-log.md)

Two later Grok attempts produced no checkpoint. Astra produced a checkpoint
that rejected every test string. [Scratch follow-up results](../scratch_followups/README.md)

[Detailed tables](tables.md) · [Scores as CSV](main_table.csv) ·
[Closing-order accuracy by depth](figure1_closing_order_by_depth.png) ·
[Accuracy by error type](figure2_family_accuracy.png)

## Reproduce the scratch scores locally

The saved [weight program](weight_program.json) is enough to reconstruct and
score the generated model. From the repo root, with the PyTorch extra
installed, run:

```sh
PYTHONPATH=src python3 -m dyck.wsp_scratch_cli artifacts/repro/grok-scratch \
  --run-id grok-scratch-replay --seed 167 --provider static --zero-default \
  --prompt-version framed-v1 \
  --response-file results/grok47_scratch_seed167/weight_program.json
PYTHONPATH=src python3 scripts/evaluate.py --condition wsp_one_shot_scratch \
  --wsp-run-dir artifacts/repro/grok-scratch --seed 167 --attempt replay \
  --output-dir artifacts/repro/grok-scratch-test
```

These commands use the saved response locally. For the gradient-trained model,
see the [baseline training instructions](../../docs/model-and-training.md).

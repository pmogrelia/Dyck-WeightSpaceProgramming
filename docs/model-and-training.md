# LSTM model and training

The target is a binary Dyck-2 acceptor with a 14-dimensional embedding, one
unidirectional LSTM layer with 16 hidden units, and a linear output head.
It reads a complete packed sequence of raw brackets and returns one logit
from the final hidden state. The model has 2,163 trainable parameters.
The architecture is inspired by recurrent models for bounded hierarchical
language generation. Our task is binary recognition.
[Hewitt et al. (2020)](https://aclanthology.org/2020.emnlp-main.156/)

## Training settings

| Stage | Data | Start | Settings |
| --- | --- | --- | --- |
| Initial training | 615 `base_train` strings | Randomly initialized LSTM | Adam, learning rate 0.01, batch size 32, 120 epochs |
| Gradient fine-tuning | 135 `adaptation` strings | Published seed-167 baseline | Adam, learning rate 0.001, batch size 32, 5 epochs |

Both stages use binary cross-entropy with logits and positive-class weight 4
for the 1:4 valid-to-invalid ratio. The initial training script saves the final
epoch. Baselines were trained for seeds 167, 168, and 169. The full comparison
uses seed 167.

## Train and fine-tune locally

Install the model extra as shown in the [main README](../README.md#run-it). Run these
commands from the repository root with fresh output paths.

```sh
python scripts/lstm_train_baseline.py artifacts/training/baseline-167 \
  --seed 167 --epochs 120 --learning-rate 0.01 --batch-size 32

python scripts/lstm_fine_tune.py results/final_comparison/baseline/baseline.pt \
  artifacts/training/fine-tuned-167 \
  --seed 167 --epochs 5 --learning-rate 0.001 --batch-size 32
```

Use the published baseline for the exact source checkpoint used by the
published comparison and by the saved repair edits. Local PyTorch versions may serialize
newly trained checkpoints differently. Each training output includes a
checkpoint, its manifest, and a JSON training log. The published
[matched fine-tuning log](../results/final_comparison/fine_tuned/training_log.json)
records the baseline and dataset hashes. Both fine-tuning and repair start
independently from the baseline.

## Inspect the published model

```sh
dyck-wsp inspect results/final_comparison/baseline/baseline.pt
```

The [baseline manifest](../results/final_comparison/baseline/baseline.pt.manifest.json)
records the parameter shapes and checkpoint hash. [Evaluation protocol](evaluation-protocol.md)

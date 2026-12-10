# LSTM model handoff

We agreed to use a binary RNN acceptor. Our primary RNN is an LSTM inspired by
[Hewitt et al. (2020)](https://aclanthology.org/2020.emnlp-main.156/): a
14-dimensional embedding, one unidirectional LSTM layer with hidden size 16,
and a binary classifier head. It has **2,163 trainable parameters**.

The paper used an LSTM to predict the next token. We retain our whole-string
acceptor task, so this is a paper-inspired adaptation rather than a replication.

## What the training owner does

Install the model dependency:

```bash
python3 -m pip install -e '.[model]'
```

Use `load_acceptor_examples(...)` to load `base_train`, batch with
`collate_acceptor_batch(...)`, and train `LSTMAcceptor()` with
`BCEWithLogitsLoss`. The model returns one raw logit per string; do not add a
sigmoid inside the model.

```python
from pathlib import Path

from dyck.acceptor import load_acceptor_examples
from dyck.lstm_acceptor import LSTMAcceptor
from dyck.weight_editing import save_checkpoint

examples = load_acceptor_examples(
    Path("data/master/v1/records.jsonl"),
    split="base_train",
    stage="initial_training",
)
model = LSTMAcceptor()

# Train model, then save it through the shared contract.
manifest = save_checkpoint(
    Path("artifacts/checkpoints/lstm_seed167_baseline.pt"),
    model,
    {"condition": "baseline", "seed": 167},
)
```

The reproducible baseline command is `scripts/lstm_train_baseline.py`. The
training owner chooses and records the optimizer, learning rate, epochs, batch
size, early stopping, and seeds. Please do not change the model dimensions or
checkpoint format without checking with the group.

```bash
PYTHONPATH=src python3 scripts/lstm_train_baseline.py \
  artifacts/baseline/seed167 \
  --seed 167 --epochs 120 --learning-rate 0.01 --batch-size 32
```

The master data contains four invalid examples per valid example. Training must
account for that 1:4 class ratio, for example with `pos_weight=4` in
`BCEWithLogitsLoss`, and should report balanced accuracy rather than accuracy
alone. A non-final smoke pilot is available:

```bash
PYTHONPATH=src python3 scripts/lstm_smoke_pilot.py
```

With seed 167 and the default settings, it reached 100% training balanced
accuracy and 99.4% validation balanced accuracy. This only verifies that the
small model can learn; it is not the final baseline or a held-out result.

## Run the gradient-based adaptation baseline

After training and saving the shared starting LSTM, fine-tune it with Adam on
the frozen adaptation split. This example uses five epochs and a learning rate
of 0.001. Use the team's agreed settings for final runs.

```bash
PYTHONPATH=src python3 scripts/lstm_fine_tune.py \
  artifacts/checkpoints/lstm_seed167_baseline.pt \
  artifacts/fine_tuning/seed167 \
  --seed 167 --epochs 5 --learning-rate 0.001
```

The new run directory contains `fine_tuned.pt`, its checkpoint manifest, and
`training_log.json` with per-epoch loss, settings, and source checkpoint,
output checkpoint, and dataset manifest hashes.

## What comes back to the WSP owner

For each seed, send:

- the trained `.pt` checkpoint;
- its `.pt.manifest.json` file;
- the training config/log; and
- the exact dataset-manifest checksum.

The baseline and both adaptation conditions must start from the same trained
checkpoint hash. Track 3 will verify that hash, export its weights, run the
editing protocol, and write the edited model to a new checkpoint.

```bash
dyck-wsp inspect artifacts/checkpoints/lstm_seed167_baseline.pt
dyck-wsp export artifacts/checkpoints/lstm_seed167_baseline.pt artifacts/wsp/weights.json
dyck-wsp apply artifacts/checkpoints/lstm_seed167_baseline.pt \
  artifacts/wsp/edit.json artifacts/checkpoints/lstm_seed167_edited.pt
```

The detailed planning notes are maintained privately. This file contains the
public handoff contract needed to train and return the model.

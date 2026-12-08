# GRU model handoff

We agreed to use a binary RNN acceptor. The shared model is now fixed: a
32-dimensional embedding, one unidirectional GRU layer with hidden size 64, and
a binary classifier head. It has **19,105 trainable parameters**.

## What the training owner does

Install the model dependency:

```bash
python3 -m pip install -e '.[model]'
```

Use `load_acceptor_examples(...)` to load `base_train`, batch with
`collate_acceptor_batch(...)`, and train `GRUAcceptor()` with
`BCEWithLogitsLoss`. The model returns one raw logit per string; do not add a
sigmoid inside the model.

```python
from pathlib import Path

from dyck.acceptor import load_acceptor_examples
from dyck.gru_acceptor import GRUAcceptor
from dyck.weight_editing import save_checkpoint

examples = load_acceptor_examples(
    Path("data/master/v1/records.jsonl"),
    split="base_train",
    stage="initial_training",
)
model = GRUAcceptor()

# Train model, then save it through the shared contract.
manifest = save_checkpoint(
    Path("artifacts/checkpoints/gru_seed167_baseline.pt"),
    model,
    {"condition": "baseline", "seed": 167},
)
```

The training owner chooses and records the optimizer, learning rate, epochs,
batch size, early stopping, and seeds. Please do not change the model dimensions
or checkpoint format without checking with the group.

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
dyck-wsp inspect artifacts/checkpoints/gru_seed167_baseline.pt
dyck-wsp export artifacts/checkpoints/gru_seed167_baseline.pt artifacts/wsp/weights.json
dyck-wsp apply artifacts/checkpoints/gru_seed167_baseline.pt \
  artifacts/wsp/edit.json artifacts/checkpoints/gru_seed167_edited.pt
```

The full interface and responsibility boundary are in
[PRD 004](docs/prds/004-gru-acceptor-wsp-handoff.md).

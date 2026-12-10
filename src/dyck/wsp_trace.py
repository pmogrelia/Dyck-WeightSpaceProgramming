"""Forward traces for a matched pair of adaptation examples."""

import torch

from .weight_editing import load_checkpoint


def trace_adaptation_pair(checkpoint, diagnostics, negative_id, *, excluded_pair_ids=()):
    rows = diagnostics["predictions"]
    negative = next(
        (row for row in rows if row["example_id"] == negative_id and row["label"] == 0),
        None,
    )
    if negative is None:
        raise ValueError("negative_example_id must identify an invalid adaptation example")
    if negative["pair_id"] in excluded_pair_ids:
        raise ValueError("V3 requires four distinct matched pairs")
    valid = next(row for row in rows if row["pair_id"] == negative["pair_id"] and row["label"] == 1)
    model, _ = load_checkpoint(checkpoint)
    model.eval()

    def trace(row):
        ids = torch.tensor([row["token_ids"]], dtype=torch.long)
        embedded = model.embedding(ids)
        state = None
        steps = []
        for index, token in enumerate(row["token_ids"]):
            _, state = model.lstm(embedded[:, index:index + 1], state)
            hidden, cell = state
            steps.append({
                "token_id": token,
                "hidden": [round(value, 4) for value in hidden[0, 0].tolist()],
                "cell": [round(value, 4) for value in cell[0, 0].tolist()],
            })
        logit = model.classifier(state[0][-1]).item()
        return {"example_id": row["example_id"], "label": row["label"],
                "final_logit": round(logit, 6), "steps": steps}

    with torch.inference_mode():
        return {"pair_id": negative["pair_id"], "corruption_type": negative["corruption_type"],
                "valid": trace(valid), "invalid": trace(negative)}

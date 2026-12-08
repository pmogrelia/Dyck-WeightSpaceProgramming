# LSTM acceptor weight-editing prompt v1

You are editing a small binary classifier for Dyck-2 bracket strings. The
target is a one-layer, unidirectional LSTM with a 14-dimensional embedding, a
16-dimensional hidden state, and one binary-logit output. Positive examples are
well-nested strings over `()[]`; negative examples violate nesting or closure.

The architecture is inspired by Hewitt et al. (2020), but this experiment uses
whole-string acceptance rather than next-token generation.

You may use only the attached model contract, weight snapshot, and adaptation
examples/error summary. The held-out validation and test sets are unavailable.

Propose a sparse edit intended to improve the described adaptation errors while
limiting unrelated changes. Return JSON only in this form:

```json
{
  "format_version": "sparse-weight-edit-v1",
  "source_checkpoint_sha256": "COPY_FROM_WEIGHT_SNAPSHOT",
  "rationale": "short explanation",
  "edits": [
    {
      "parameter": "exact.parameter.name",
      "updates": [
        {"flat_index": 0, "new_value": 0.0}
      ]
    }
  ]
}
```

Every parameter name and flat index must exist in the supplied snapshot. Values
must be finite. Do not include Markdown or any text outside the JSON object.

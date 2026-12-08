# Data directory

`fixtures/` contains a tiny deterministic corpus used as a human-readable schema
example. `master/v1/` is the frozen architecture-neutral corpus used as the
source for later task adapters. Other generated datasets should be placed under
`generated/` and are ignored by Git by default.

Every generated dataset directory must contain `records.jsonl`, `config.json`,
`quality_report.json`, and `manifest.json`. Do not edit generated records by
hand; change the versioned configuration and regenerate them.

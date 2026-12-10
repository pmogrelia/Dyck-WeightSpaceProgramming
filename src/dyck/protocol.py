"""Decision-independent data visibility and experiment logging contracts."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

SEALED_TEST_SPLITS = (
    "test_in_distribution",
    "test_depth_generalization",
    "test_length_generalization",
    "test_depth_and_length_generalization",
)

ALLOWED_SPLITS_BY_STAGE = {
    "initial_training": ("base_train",),
    "fine_tuning": ("adaptation",),
    "weight_editing": ("adaptation",),
    "weight_generation": (),
    "model_selection": ("validation",),
    "final_evaluation": SEALED_TEST_SPLITS,
}


def assert_split_access(stage: str, split: str) -> None:
    """Raise when an experimental stage attempts unauthorized data access."""

    if stage not in ALLOWED_SPLITS_BY_STAGE:
        raise ValueError("unknown experimental stage: {}".format(stage))
    if split not in ALLOWED_SPLITS_BY_STAGE[stage]:
        raise PermissionError(
            "stage {!r} may not access split {!r}".format(stage, split)
        )


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    timestamp_utc: str
    condition: str
    stage: str
    seed: int
    source_checkpoint_id: str
    output_checkpoint_id: str
    dataset_manifest_sha256: str
    visible_splits: Tuple[str, ...]
    command: str
    configuration: Dict[str, Any]
    target_architecture: Optional[str] = None
    objective: Optional[str] = None
    editing_provider: Optional[str] = None
    editing_model: Optional[str] = None
    prompt_path: Optional[str] = None
    response_path: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cost_usd: Optional[float] = None
    runtime_seconds: Optional[float] = None
    changed_parameter_count: Optional[int] = None
    changed_parameter_fraction: Optional[float] = None
    artifact_paths: Tuple[str, ...] = ()
    notes: str = ""

    def validate(self) -> None:
        if not self.run_id or not self.timestamp_utc:
            raise ValueError("run_id and timestamp_utc are required")
        if self.condition not in {
            "baseline",
            "fine_tuned",
            "weight_edited",
            "weight_generated",
        }:
            raise ValueError("unsupported condition: {}".format(self.condition))
        if not self.source_checkpoint_id or not self.output_checkpoint_id:
            raise ValueError("source and output checkpoint IDs are required")
        if len(self.dataset_manifest_sha256) != 64:
            raise ValueError("dataset_manifest_sha256 must be a 64-character checksum")
        if not self.visible_splits and self.stage != "weight_generation":
            raise ValueError("at least one visible split is required")
        known_splits = {
            split
            for splits in ALLOWED_SPLITS_BY_STAGE.values()
            for split in splits
        }
        unknown = set(self.visible_splits) - known_splits
        if unknown:
            raise ValueError("unknown visible splits: {}".format(sorted(unknown)))
        for split in self.visible_splits:
            assert_split_access(self.stage, split)
        if self.condition == "weight_edited":
            required = (
                self.editing_provider,
                self.editing_model,
                self.prompt_path,
                self.response_path,
            )
            if not all(required):
                raise ValueError(
                    "weight-edited runs require provider, model, prompt, and response"
                )
        if self.condition == "weight_generated":
            required = (
                self.editing_provider,
                self.editing_model,
                self.prompt_path,
                self.response_path,
            )
            if not all(required):
                raise ValueError(
                    "weight-generated runs require provider, model, prompt, and response"
                )
        if self.changed_parameter_fraction is not None and not (
            0.0 <= self.changed_parameter_fraction <= 1.0
        ):
            raise ValueError("changed_parameter_fraction must be between 0 and 1")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        value = asdict(self)
        value["visible_splits"] = list(self.visible_splits)
        value["artifact_paths"] = list(self.artifact_paths)
        return value


def write_run_record(path: Path, record: RunRecord) -> None:
    """Validate and write a deterministic JSON run record."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(record.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")

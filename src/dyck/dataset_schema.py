"""Portable dataset configuration and record schemas."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class SplitConfig:
    train_max_depth: int = 4
    train_max_length: int = 16
    depth_ood_min: int = 5
    depth_ood_max: int = 8
    length_ood_min: int = 18
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    test_fraction: float = 0.1

    def validate(self) -> None:
        if self.train_max_depth < 0 or self.train_max_length < 0:
            raise ValueError("training depth and length limits must be non-negative")
        if self.depth_ood_min <= self.train_max_depth:
            raise ValueError("depth_ood_min must exceed train_max_depth")
        if self.depth_ood_max < self.depth_ood_min:
            raise ValueError("depth_ood_max must be at least depth_ood_min")
        if self.length_ood_min <= self.train_max_length:
            raise ValueError("length_ood_min must exceed train_max_length")
        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-9:
            raise ValueError("in-distribution split fractions must sum to 1")
        if min(self.train_fraction, self.validation_fraction, self.test_fraction) < 0:
            raise ValueError("split fractions must be non-negative")


@dataclass(frozen=True)
class GenerationConfig:
    seed: int = 167
    valid_count: int = 100
    invalid_per_valid: int = 1
    min_length: int = 4
    max_length: int = 16
    min_depth: int = 1
    max_depth: int = 8
    include_eos: bool = False
    corruption_types: Tuple[str, ...] = ("closing_order",)
    max_attempts: int = 100000
    schema_version: str = "1.0"
    split: SplitConfig = field(default_factory=SplitConfig)

    def validate(self) -> None:
        if self.valid_count <= 0:
            raise ValueError("valid_count must be positive")
        if self.invalid_per_valid < 0:
            raise ValueError("invalid_per_valid must be non-negative")
        if self.min_length < 0 or self.max_length < self.min_length:
            raise ValueError("invalid length range")
        if self.min_length % 2 or self.max_length % 2:
            raise ValueError("Dyck sequence length bounds must be even")
        if self.min_depth < 0 or self.max_depth < self.min_depth:
            raise ValueError("invalid depth range")
        if self.max_depth > self.max_length // 2:
            raise ValueError("max_depth cannot exceed the number of bracket pairs")
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        supported = {"closing_order"}
        unknown = set(self.corruption_types) - supported
        if unknown:
            raise ValueError("unsupported corruption types: {}".format(sorted(unknown)))
        if self.invalid_per_valid and not self.corruption_types:
            raise ValueError("at least one corruption type is required")
        self.split.validate()
        for depth in range(self.min_depth, self.max_depth + 1):
            if not (
                depth <= self.split.train_max_depth
                or self.split.depth_ood_min <= depth <= self.split.depth_ood_max
            ):
                raise ValueError(
                    "depth {} falls outside the configured train/OOD ranges".format(depth)
                )
        for length in range(self.min_length, self.max_length + 1, 2):
            if not (
                length <= self.split.train_max_length
                or length >= self.split.length_ood_min
            ):
                raise ValueError(
                    "length {} falls outside the configured train/OOD ranges".format(length)
                )

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result["corruption_types"] = list(self.corruption_types)
        return result


@dataclass(frozen=True)
class ExampleRecord:
    schema_version: str
    example_id: str
    pair_id: str
    source_valid_id: Optional[str]
    tokens: Tuple[str, ...]
    is_valid: bool
    length: int
    max_depth_reached: int
    reference_depth: int
    token_counts: Tuple[Tuple[str, int], ...]
    corruption_type: Optional[str]
    first_error_index: Optional[int]
    observed_error_type: Optional[str]
    prefix_targets: Tuple[Dict[str, Any], ...]
    split: str
    generation_config_id: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "example_id": self.example_id,
            "pair_id": self.pair_id,
            "source_valid_id": self.source_valid_id,
            "tokens": list(self.tokens),
            "is_valid": self.is_valid,
            "length": self.length,
            "max_depth_reached": self.max_depth_reached,
            "reference_depth": self.reference_depth,
            "token_counts": dict(self.token_counts),
            "corruption_type": self.corruption_type,
            "first_error_index": self.first_error_index,
            "observed_error_type": self.observed_error_type,
            "prefix_targets": list(self.prefix_targets),
            "split": self.split,
            "generation_config_id": self.generation_config_id,
        }

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "ExampleRecord":
        token_order = ("(", "[", ")", "]")
        counts = value["token_counts"]
        return cls(
            schema_version=value["schema_version"],
            example_id=value["example_id"],
            pair_id=value["pair_id"],
            source_valid_id=value.get("source_valid_id"),
            tokens=tuple(value["tokens"]),
            is_valid=bool(value["is_valid"]),
            length=int(value["length"]),
            max_depth_reached=int(value["max_depth_reached"]),
            reference_depth=int(value["reference_depth"]),
            token_counts=tuple((token, int(counts.get(token, 0))) for token in token_order),
            corruption_type=value.get("corruption_type"),
            first_error_index=value.get("first_error_index"),
            observed_error_type=value.get("observed_error_type"),
            prefix_targets=tuple(value["prefix_targets"]),
            split=value["split"],
            generation_config_id=value["generation_config_id"],
        )


@dataclass
class GenerationStats:
    attempts: int = 0
    rejected_duplicate_valid: int = 0
    rejected_depth: int = 0
    rejected_no_corruption: int = 0
    rejected_duplicate_corruption: int = 0
    accepted_valid: int = 0
    accepted_invalid: int = 0

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)

"""Deterministic pair-level split assignment and integrity audits."""

import hashlib
from collections import defaultdict
from typing import Any, DefaultDict, Dict, Iterable, List, Set, Tuple

from .dataset_schema import ExampleRecord, SplitConfig


def _stable_fraction(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    integer = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return integer / float(2 ** 64)


def assign_split(
    pair_id: str, reference_depth: int, length: int, config: SplitConfig
) -> str:
    """Assign a whole pair group to an experimental partition."""

    config.validate()
    if reference_depth < 0 or length < 0:
        raise ValueError("reference depth and length must be non-negative")
    if config.train_max_depth < reference_depth < config.depth_ood_min:
        raise ValueError("reference depth falls into an unassigned split gap")
    if reference_depth > config.depth_ood_max:
        raise ValueError("reference depth exceeds depth_ood_max")
    if config.train_max_length < length < config.length_ood_min:
        raise ValueError("length falls into an unassigned split gap")

    depth_ood = config.depth_ood_min <= reference_depth <= config.depth_ood_max
    length_ood = length >= config.length_ood_min

    if depth_ood and length_ood:
        return "test_depth_and_length_generalization"
    if depth_ood:
        return "test_depth_generalization"
    if length_ood:
        return "test_length_generalization"

    fraction = _stable_fraction(pair_id)
    if fraction < config.base_train_fraction:
        return "base_train"
    if fraction < config.base_train_fraction + config.adaptation_fraction:
        return "adaptation"
    if fraction < (
        config.base_train_fraction
        + config.adaptation_fraction
        + config.validation_fraction
    ):
        return "validation"
    return "test_in_distribution"


def audit_records(records: Iterable[ExampleRecord]) -> Dict[str, Any]:
    """Detect duplicate IDs, sequence leakage, pair leakage, and label conflicts."""

    records = list(records)
    example_ids: Set[str] = set()
    duplicate_example_ids: List[str] = []
    sequence_rows: DefaultDict[Tuple[str, ...], List[ExampleRecord]] = defaultdict(list)
    pair_splits: DefaultDict[str, Set[str]] = defaultdict(set)

    for record in records:
        if record.example_id in example_ids:
            duplicate_example_ids.append(record.example_id)
        example_ids.add(record.example_id)
        sequence_rows[record.tokens].append(record)
        pair_splits[record.pair_id].add(record.split)

    duplicate_sequences = []
    contradictory_labels = []
    cross_split_sequences = []
    for tokens, rows in sequence_rows.items():
        if len(rows) > 1:
            duplicate_sequences.append(list(tokens))
        if len({row.is_valid for row in rows}) > 1:
            contradictory_labels.append(list(tokens))
        if len({row.split for row in rows}) > 1:
            cross_split_sequences.append(list(tokens))

    pair_split_leakage = sorted(
        pair_id for pair_id, splits in pair_splits.items() if len(splits) > 1
    )
    result: Dict[str, Any] = {
        "duplicate_example_ids": sorted(set(duplicate_example_ids)),
        "duplicate_sequences": duplicate_sequences,
        "contradictory_labels": contradictory_labels,
        "cross_split_sequences": cross_split_sequences,
        "pair_split_leakage": pair_split_leakage,
    }
    result["passed"] = not any(result[key] for key in result if key != "passed")
    return result

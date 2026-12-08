"""Deterministic valid-string and paired-dataset generation."""

import hashlib
import json
import random
from collections import Counter
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from .corruptions import CORRUPTION_PROPERTIES, generate_corruptions
from .dataset_schema import ExampleRecord, GenerationConfig, GenerationStats
from .language import EOS, OPEN_TO_CLOSE, analyze_prefixes, summarize, validate
from .splits import assign_split


class GenerationExhausted(RuntimeError):
    """Raised when the requested constrained corpus cannot be produced."""


def _stable_id(prefix: str, value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "{}-{}".format(prefix, hashlib.sha256(encoded).hexdigest()[:16])


def enumerate_valid_sequences(
    *,
    min_length: int,
    max_length: int,
    min_depth: int = 0,
    max_depth: Optional[int] = None,
) -> Iterator[Tuple[str, ...]]:
    """Enumerate bounded valid Dyck-2 strings in deterministic order."""

    if min_length < 0 or max_length < min_length or min_length % 2 or max_length % 2:
        raise ValueError("length bounds must be non-negative, ordered, and even")
    effective_max_depth = max_depth if max_depth is not None else max_length // 2
    if min_depth < 0 or effective_max_depth < min_depth:
        raise ValueError("invalid depth bounds")

    for length in range(min_length, max_length + 1, 2):
        pair_count = length // 2

        def walk(
            prefix: Tuple[str, ...],
            stack: Tuple[str, ...],
            opens_used: int,
            deepest: int,
        ) -> Iterator[Tuple[str, ...]]:
            if len(prefix) == length:
                if not stack and opens_used == pair_count and min_depth <= deepest <= effective_max_depth:
                    yield prefix
                return

            remaining_after = length - len(prefix) - 1
            if opens_used < pair_count and len(stack) < effective_max_depth:
                for open_token in OPEN_TO_CLOSE:
                    new_stack = stack + (open_token,)
                    if len(new_stack) <= remaining_after:
                        yield from walk(
                            prefix + (open_token,),
                            new_stack,
                            opens_used + 1,
                            max(deepest, len(new_stack)),
                        )
            if stack:
                yield from walk(
                    prefix + (OPEN_TO_CLOSE[stack[-1]],),
                    stack[:-1],
                    opens_used,
                    deepest,
                )

        yield from walk((), (), 0, 0)


def _random_valid_sequence(
    rng: random.Random, length: int, max_depth: int
) -> Tuple[str, ...]:
    pair_count = length // 2
    stack: List[str] = []
    tokens: List[str] = []
    opens_used = 0

    while len(tokens) < length:
        remaining_after = length - len(tokens) - 1
        actions: List[str] = []
        if opens_used < pair_count and len(stack) < max_depth and len(stack) + 1 <= remaining_after:
            actions.extend(["open_paren", "open_square"])
        if stack:
            actions.append("close")
        if not actions:
            raise GenerationExhausted("no legal constructive action remains")
        action = rng.choice(actions)
        if action == "open_paren":
            tokens.append("(")
            stack.append("(")
            opens_used += 1
        elif action == "open_square":
            tokens.append("[")
            stack.append("[")
            opens_used += 1
        else:
            tokens.append(OPEN_TO_CLOSE[stack.pop()])

    sequence = tuple(tokens)
    if not validate(sequence).is_valid:
        raise AssertionError("constructive sampler emitted an invalid sequence")
    return sequence


def _prefix_targets(tokens: Sequence[str]) -> Tuple[Dict[str, Any], ...]:
    targets = []
    for state in analyze_prefixes(tokens):
        targets.append(
            {
                "prefix_length": state.prefix_length,
                "current_depth": state.current_depth,
                "is_extendable": state.is_extendable,
                "legal_next_tokens": list(state.legal_next_tokens),
                "eos_legal": state.eos_legal,
                "error_type": state.error_type,
            }
        )
    return tuple(targets)


def _make_record(
    tokens: Tuple[str, ...],
    *,
    is_valid: bool,
    pair_id: str,
    source_valid_id: Optional[str],
    reference_depth: int,
    corruption_type: Optional[str],
    corruption_properties: Tuple[Tuple[str, bool], ...],
    split: str,
    config_id: str,
    schema_version: str,
) -> ExampleRecord:
    validation = validate(tokens)
    if validation.is_valid != is_valid:
        raise AssertionError("record label disagrees with the canonical validator")
    summary = summarize(tokens)
    payload = {"tokens": list(tokens), "is_valid": is_valid, "pair_id": pair_id}
    return ExampleRecord(
        schema_version=schema_version,
        example_id=_stable_id("ex", payload),
        pair_id=pair_id,
        source_valid_id=source_valid_id,
        tokens=tokens,
        is_valid=is_valid,
        length=summary.length,
        max_depth_reached=summary.max_depth_reached,
        reference_depth=reference_depth,
        token_counts=summary.token_counts,
        corruption_type=corruption_type,
        corruption_properties=corruption_properties,
        first_error_index=summary.first_error_index,
        observed_error_type=summary.error_type,
        prefix_targets=_prefix_targets(tokens),
        split=split,
        generation_config_id=config_id,
    )


def generate_records(
    config: GenerationConfig,
) -> Tuple[Tuple[ExampleRecord, ...], GenerationStats]:
    """Generate complete valid/invalid pair groups under ``config``."""

    config.validate()
    rng = random.Random(config.seed)
    stats = GenerationStats()
    config_id = _stable_id("cfg", config.to_dict())
    records: List[ExampleRecord] = []
    used_valid: Set[Tuple[str, ...]] = set()
    used_invalid: Set[Tuple[str, ...]] = set()
    target_depths = list(range(config.min_depth, config.max_depth + 1))
    exact_strata = [
        (depth, length)
        for length in range(config.min_length, config.max_length + 1, 2)
        for depth in target_depths
        if 2 * depth <= length
    ]
    if config.valid_per_stratum is not None:
        target_schedule = []
        maximum_quota = max(
            config.quota_for(depth, length) for depth, length in exact_strata
        )
        for quota_index in range(maximum_quota):
            for depth, length in exact_strata:
                if quota_index < config.quota_for(depth, length):
                    target_schedule.append((depth, length))
        requested_valid = len(target_schedule)
    else:
        target_schedule = []
        requested_valid = config.valid_count

    while stats.accepted_valid < requested_valid and stats.attempts < config.max_attempts:
        stats.attempts += 1
        if config.valid_per_stratum is not None:
            target_depth, length = target_schedule[stats.accepted_valid]
        else:
            target_depth = target_depths[stats.accepted_valid % len(target_depths)]
            minimum_compatible_length = max(config.min_length, 2 * target_depth)
            compatible_lengths = list(
                range(minimum_compatible_length, config.max_length + 1, 2)
            )
            if not compatible_lengths:
                raise GenerationExhausted(
                    "no configured sequence length can realize depth {}".format(target_depth)
                )
            length = rng.choice(compatible_lengths)
        bracket_tokens = _random_valid_sequence(rng, length, target_depth)
        if bracket_tokens in used_valid:
            stats.rejected_duplicate_valid += 1
            continue
        depth = validate(bracket_tokens).max_depth_reached
        if depth != target_depth:
            stats.rejected_depth += 1
            continue

        selected_corruptions: List[Tuple[str, Tuple[str, ...]]] = []
        corruption_failure = False
        local_seen: Set[Tuple[str, ...]] = set()
        for corruption_type in config.corruption_types:
            candidates = list(generate_corruptions(bracket_tokens, corruption_type))
            rng.shuffle(candidates)
            usable = []
            for candidate in candidates:
                if candidate in used_invalid or candidate in local_seen or candidate in used_valid:
                    stats.rejected_duplicate_corruption += 1
                    continue
                usable.append(candidate)
            if len(usable) < config.invalid_per_corruption:
                corruption_failure = True
                break
            for candidate in usable[: config.invalid_per_corruption]:
                local_seen.add(candidate)
                selected_corruptions.append((corruption_type, candidate))

        if corruption_failure:
            stats.rejected_no_corruption += 1
            continue

        pair_id = _stable_id("pair", list(bracket_tokens))
        split = assign_split(pair_id, depth, len(bracket_tokens), config.split)
        stored_valid_tokens = bracket_tokens + ((EOS,) if config.include_eos else ())
        valid_record = _make_record(
            stored_valid_tokens,
            is_valid=True,
            pair_id=pair_id,
            source_valid_id=None,
            reference_depth=depth,
            corruption_type=None,
            corruption_properties=(),
            split=split,
            config_id=config_id,
            schema_version=config.schema_version,
        )
        records.append(valid_record)
        used_valid.add(bracket_tokens)
        stats.accepted_valid += 1

        for corruption_type, invalid_tokens in selected_corruptions:
            stored_invalid_tokens = invalid_tokens + ((EOS,) if config.include_eos else ())
            records.append(
                _make_record(
                    stored_invalid_tokens,
                    is_valid=False,
                    pair_id=pair_id,
                    source_valid_id=valid_record.example_id,
                    reference_depth=depth,
                    corruption_type=corruption_type,
                    corruption_properties=tuple(
                        sorted(CORRUPTION_PROPERTIES[corruption_type].items())
                    ),
                    split=split,
                    config_id=config_id,
                    schema_version=config.schema_version,
                )
            )
            used_invalid.add(invalid_tokens)
            stats.accepted_invalid += 1

    if stats.accepted_valid < requested_valid:
        raise GenerationExhausted(
            "generated {} of {} requested valid pair groups after {} attempts; "
            "relax constraints or increase max_attempts".format(
                stats.accepted_valid, requested_valid, stats.attempts
            )
        )

    records.sort(key=lambda record: (record.split, record.pair_id, not record.is_valid, record.example_id))
    return tuple(records), stats


def count_by(records: Sequence[ExampleRecord], field: str) -> Dict[str, int]:
    counts = Counter(str(getattr(record, field)) for record in records)
    return dict(sorted(counts.items()))

"""Immutable public result types for the Dyck language layer."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class ValidationResult:
    is_valid: bool
    error_type: Optional[str]
    first_error_index: Optional[int]
    max_depth_reached: int
    final_stack: Tuple[str, ...]
    consumed_token_count: int


@dataclass(frozen=True)
class PrefixState:
    prefix_length: int
    current_depth: int
    is_extendable: bool
    legal_next_tokens: Tuple[str, ...]
    eos_legal: bool
    error_type: Optional[str]


@dataclass(frozen=True)
class SequenceSummary:
    length: int
    max_depth_reached: int
    final_depth: int
    token_counts: Tuple[Tuple[str, int], ...]
    is_valid: bool
    error_type: Optional[str]
    first_error_index: Optional[int]

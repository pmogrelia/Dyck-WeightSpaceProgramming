"""Canonical Dyck-2 validation and prefix analysis.

This module intentionally uses only standard Python values. Model-specific
token IDs, tensors, padding, and batching belong in future adapter modules.
"""

from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple

from .types import PrefixState, SequenceSummary, ValidationResult
from .vocabulary import EOS

OPEN_TO_CLOSE = {"(": ")", "[": "]"}
CLOSE_TO_OPEN = {close: open_ for open_, close in OPEN_TO_CLOSE.items()}
OPEN_TOKENS = tuple(OPEN_TO_CLOSE)
CLOSE_TOKENS = tuple(CLOSE_TO_OPEN)
TOKENS = OPEN_TOKENS + CLOSE_TOKENS


def _check_depth_bound(max_allowed_depth: Optional[int]) -> None:
    if max_allowed_depth is not None and max_allowed_depth < 0:
        raise ValueError("max_allowed_depth must be non-negative or None")


def _result(
    *,
    is_valid: bool,
    error_type: Optional[str],
    first_error_index: Optional[int],
    max_depth_reached: int,
    stack: List[str],
    consumed_token_count: int,
) -> ValidationResult:
    return ValidationResult(
        is_valid=is_valid,
        error_type=error_type,
        first_error_index=first_error_index,
        max_depth_reached=max_depth_reached,
        final_stack=tuple(stack),
        consumed_token_count=consumed_token_count,
    )


def validate(
    tokens: Sequence[str],
    *,
    max_allowed_depth: Optional[int] = None,
    require_eos: bool = False,
) -> ValidationResult:
    """Validate a complete symbolic Dyck-2 sequence.

    Error indices are zero-based. End-of-input errors use ``len(tokens)``.
    The first structural error wins.
    """

    _check_depth_bound(max_allowed_depth)
    stack: List[str] = []
    max_depth = 0
    saw_eos = False

    for index, token in enumerate(tokens):
        if saw_eos:
            return _result(
                is_valid=False,
                error_type="token_after_eos",
                first_error_index=index,
                max_depth_reached=max_depth,
                stack=stack,
                consumed_token_count=index + 1,
            )

        if token == EOS:
            saw_eos = True
            if stack:
                return _result(
                    is_valid=False,
                    error_type="early_eos",
                    first_error_index=index,
                    max_depth_reached=max_depth,
                    stack=stack,
                    consumed_token_count=index + 1,
                )
            continue

        if token in OPEN_TO_CLOSE:
            stack.append(token)
            max_depth = max(max_depth, len(stack))
            if max_allowed_depth is not None and len(stack) > max_allowed_depth:
                return _result(
                    is_valid=False,
                    error_type="depth_exceeded",
                    first_error_index=index,
                    max_depth_reached=max_depth,
                    stack=stack,
                    consumed_token_count=index + 1,
                )
            continue

        if token in CLOSE_TO_OPEN:
            if not stack:
                return _result(
                    is_valid=False,
                    error_type="unexpected_close",
                    first_error_index=index,
                    max_depth_reached=max_depth,
                    stack=stack,
                    consumed_token_count=index + 1,
                )
            if stack[-1] != CLOSE_TO_OPEN[token]:
                return _result(
                    is_valid=False,
                    error_type="mismatched_close",
                    first_error_index=index,
                    max_depth_reached=max_depth,
                    stack=stack,
                    consumed_token_count=index + 1,
                )
            stack.pop()
            continue

        return _result(
            is_valid=False,
            error_type="unknown_token",
            first_error_index=index,
            max_depth_reached=max_depth,
            stack=stack,
            consumed_token_count=index + 1,
        )

    if require_eos and not saw_eos:
        return _result(
            is_valid=False,
            error_type="missing_eos",
            first_error_index=len(tokens),
            max_depth_reached=max_depth,
            stack=stack,
            consumed_token_count=len(tokens),
        )

    if stack:
        return _result(
            is_valid=False,
            error_type="unclosed_open",
            first_error_index=len(tokens),
            max_depth_reached=max_depth,
            stack=stack,
            consumed_token_count=len(tokens),
        )

    return _result(
        is_valid=True,
        error_type=None,
        first_error_index=None,
        max_depth_reached=max_depth,
        stack=stack,
        consumed_token_count=len(tokens),
    )


def legal_next_tokens(
    prefix: Sequence[str], *, max_allowed_depth: Optional[int] = None
) -> Tuple[str, ...]:
    """Return legal next tokens for a valid, EOS-free prefix.

    An invalid or already terminated prefix has no legal continuation.
    """

    states = analyze_prefixes(prefix, max_allowed_depth=max_allowed_depth)
    final = states[-1]
    if not final.is_extendable:
        return ()
    tokens = list(final.legal_next_tokens)
    if final.eos_legal:
        tokens.append(EOS)
    return tuple(tokens)


def _legal_for_stack(
    stack: List[str], max_allowed_depth: Optional[int]
) -> Tuple[Tuple[str, ...], bool]:
    next_tokens: List[str] = []
    if max_allowed_depth is None or len(stack) < max_allowed_depth:
        next_tokens.extend(OPEN_TOKENS)
    if stack:
        next_tokens.append(OPEN_TO_CLOSE[stack[-1]])
    return tuple(next_tokens), not stack


def analyze_prefixes(
    tokens: Sequence[str], *, max_allowed_depth: Optional[int] = None
) -> Tuple[PrefixState, ...]:
    """Analyze the empty prefix and every successive token prefix."""

    _check_depth_bound(max_allowed_depth)
    stack: List[str] = []
    extendable = True
    error_type: Optional[str] = None
    saw_eos = False
    states: List[PrefixState] = []

    def append_state(prefix_length: int) -> None:
        if extendable and not saw_eos:
            legal, eos_legal = _legal_for_stack(stack, max_allowed_depth)
        else:
            legal, eos_legal = (), False
        states.append(
            PrefixState(
                prefix_length=prefix_length,
                current_depth=len(stack),
                is_extendable=extendable and not saw_eos,
                legal_next_tokens=legal,
                eos_legal=eos_legal,
                error_type=error_type,
            )
        )

    append_state(0)
    for index, token in enumerate(tokens):
        if not extendable or saw_eos:
            extendable = False
            error_type = error_type or "token_after_eos"
            append_state(index + 1)
            continue

        if token == EOS:
            if stack:
                extendable = False
                error_type = "early_eos"
            else:
                saw_eos = True
            append_state(index + 1)
            continue

        if token in OPEN_TO_CLOSE:
            stack.append(token)
            if max_allowed_depth is not None and len(stack) > max_allowed_depth:
                extendable = False
                error_type = "depth_exceeded"
            append_state(index + 1)
            continue

        if token in CLOSE_TO_OPEN:
            if not stack:
                extendable = False
                error_type = "unexpected_close"
            elif stack[-1] != CLOSE_TO_OPEN[token]:
                extendable = False
                error_type = "mismatched_close"
            else:
                stack.pop()
            append_state(index + 1)
            continue

        extendable = False
        error_type = "unknown_token"
        append_state(index + 1)

    return tuple(states)


def summarize(tokens: Sequence[str]) -> SequenceSummary:
    """Return model-independent structural metadata for a sequence."""

    result = validate(tokens)
    counts = Counter(token for token in tokens if token != EOS)
    ordered_counts = tuple((token, counts.get(token, 0)) for token in TOKENS)
    return SequenceSummary(
        length=sum(counts.values()),
        max_depth_reached=result.max_depth_reached,
        final_depth=len(result.final_stack),
        token_counts=ordered_counts,
        is_valid=result.is_valid,
        error_type=result.error_type,
        first_error_index=result.first_error_index,
    )


def strip_eos(tokens: Iterable[str]) -> Tuple[str, ...]:
    """Return bracket tokens only; useful for canonical content IDs."""

    return tuple(token for token in tokens if token != EOS)

"""Matched invalid-example construction with declared controls."""

from typing import List, Sequence, Tuple

from .language import CLOSE_TO_OPEN, validate

CORRUPTION_PROPERTIES = {
    "closing_order": {
        "preserves_length": True,
        "preserves_token_counts": True,
        "preserves_opening_subsequence": True,
    },
    "mismatched_close": {
        "preserves_length": True,
        "preserves_token_counts": False,
        "preserves_opening_subsequence": True,
    },
    "premature_close": {
        "preserves_length": True,
        "preserves_token_counts": True,
        "preserves_opening_subsequence": False,
    },
    "unclosed": {
        "preserves_length": True,
        "preserves_token_counts": False,
        "preserves_opening_subsequence": False,
    },
}


def closing_order_corruptions(tokens: Sequence[str]) -> Tuple[Tuple[str, ...], ...]:
    """Return invalid strings formed by swapping differently typed closers.

    This operation preserves sequence length, every token count, and the entire
    opening-token subsequence. Candidates that remain grammatical are omitted.
    """

    candidates: List[Tuple[str, ...]] = []
    seen = set()
    closing_positions = [index for index, token in enumerate(tokens) if token in CLOSE_TO_OPEN]

    for left_index, left in enumerate(closing_positions):
        for right in closing_positions[left_index + 1 :]:
            if tokens[left] == tokens[right]:
                continue
            candidate = list(tokens)
            candidate[left], candidate[right] = candidate[right], candidate[left]
            candidate_tuple = tuple(candidate)
            if candidate_tuple in seen or validate(candidate_tuple).is_valid:
                continue
            seen.add(candidate_tuple)
            candidates.append(candidate_tuple)

    return tuple(candidates)


def mismatched_close_corruptions(
    tokens: Sequence[str],
) -> Tuple[Tuple[str, ...], ...]:
    """Flip one closing-bracket type while preserving positions and openings."""

    candidates = []
    for index, token in enumerate(tokens):
        if token not in CLOSE_TO_OPEN:
            continue
        candidate = list(tokens)
        candidate[index] = "]" if token == ")" else ")"
        candidate_tuple = tuple(candidate)
        if not validate(candidate_tuple).is_valid and candidate_tuple not in candidates:
            candidates.append(candidate_tuple)
    return tuple(candidates)


def premature_close_corruptions(
    tokens: Sequence[str],
) -> Tuple[Tuple[str, ...], ...]:
    """Move a closing token to the first position, preserving counts and length."""

    candidates = []
    for index, token in enumerate(tokens):
        if token not in CLOSE_TO_OPEN or index == 0:
            continue
        candidate = (token,) + tuple(tokens[:index]) + tuple(tokens[index + 1 :])
        if not validate(candidate).is_valid and candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def unclosed_corruptions(tokens: Sequence[str]) -> Tuple[Tuple[str, ...], ...]:
    """Replace the final closer with its matching opener."""

    if not tokens or tokens[-1] not in CLOSE_TO_OPEN:
        return ()
    candidate = tuple(tokens[:-1]) + (CLOSE_TO_OPEN[tokens[-1]],)
    if validate(candidate).is_valid:
        return ()
    return (candidate,)


def generate_corruptions(
    tokens: Sequence[str], corruption_type: str
) -> Tuple[Tuple[str, ...], ...]:
    """Dispatch to a named, documented corruption family."""

    generators = {
        "closing_order": closing_order_corruptions,
        "mismatched_close": mismatched_close_corruptions,
        "premature_close": premature_close_corruptions,
        "unclosed": unclosed_corruptions,
    }
    if corruption_type not in generators:
        raise ValueError("unsupported corruption type: {}".format(corruption_type))
    return generators[corruption_type](tokens)

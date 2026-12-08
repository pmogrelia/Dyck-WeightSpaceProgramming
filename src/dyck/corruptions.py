"""Matched invalid-example construction."""

from typing import List, Sequence, Tuple

from .language import CLOSE_TO_OPEN, validate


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

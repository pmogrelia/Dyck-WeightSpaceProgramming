"""Architecture-independent records for the binary Dyck-2 acceptor task."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from .protocol import assert_split_access
from .vocabulary import encode_tokens


@dataclass(frozen=True)
class AcceptorExample:
    example_id: str
    pair_id: str
    token_ids: tuple
    label: int
    split: str
    length: int
    reference_depth: int
    corruption_type: str


def record_to_acceptor_example(record: dict) -> AcceptorExample:
    """Convert one frozen master record without changing its assignment."""

    return AcceptorExample(
        example_id=record["example_id"],
        pair_id=record["pair_id"],
        token_ids=tuple(encode_tokens(record["tokens"])),
        label=int(record["is_valid"]),
        split=record["split"],
        length=record["length"],
        reference_depth=record["reference_depth"],
        corruption_type=record.get("corruption_type") or "valid",
    )


def load_acceptor_examples(
    records_path: Path, *, split: str, stage: str
) -> List[AcceptorExample]:
    """Load one authorized split as binary-classification examples."""

    assert_split_access(stage, split)
    examples = []
    with Path(records_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["split"] == split:
                examples.append(record_to_acceptor_example(record))
    if not examples:
        raise ValueError("no records found for split {!r}".format(split))
    return examples


def batch_examples(
    examples: Sequence[AcceptorExample], batch_size: int
) -> Iterable[Sequence[AcceptorExample]]:
    """Yield deterministic slices; shuffling belongs to the training owner."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(examples), batch_size):
        yield examples[start : start + batch_size]

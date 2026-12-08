"""Canonical architecture-neutral vocabulary and integer encoding."""

from typing import Iterable, Sequence, Tuple

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"

TOKEN_TO_ID = {
    PAD: 0,
    BOS: 1,
    EOS: 2,
    "(": 3,
    ")": 4,
    "[": 5,
    "]": 6,
}
ID_TO_TOKEN = {token_id: token for token, token_id in TOKEN_TO_ID.items()}
VOCAB_SIZE = len(TOKEN_TO_ID)


def encode_tokens(
    tokens: Sequence[str],
    *,
    add_bos: bool = False,
    add_eos: bool = False,
    pad_to: int = 0,
) -> Tuple[int, ...]:
    """Encode symbolic tokens using stable IDs and optional framing/padding."""

    framed = ([BOS] if add_bos else []) + list(tokens) + ([EOS] if add_eos else [])
    unknown = [token for token in framed if token not in TOKEN_TO_ID]
    if unknown:
        raise ValueError("unknown tokens: {}".format(sorted(set(unknown))))
    if PAD in tokens or BOS in tokens:
        raise ValueError("PAD and BOS may only be added by the model adapter")
    if pad_to < 0:
        raise ValueError("pad_to must be non-negative")
    if pad_to and len(framed) > pad_to:
        raise ValueError("encoded sequence exceeds pad_to")
    encoded = [TOKEN_TO_ID[token] for token in framed]
    if pad_to:
        encoded.extend([TOKEN_TO_ID[PAD]] * (pad_to - len(encoded)))
    return tuple(encoded)


def decode_ids(
    token_ids: Iterable[int], *, strip_padding: bool = False
) -> Tuple[str, ...]:
    """Decode stable IDs, optionally removing trailing PAD tokens."""

    decoded = []
    for token_id in token_ids:
        if token_id not in ID_TO_TOKEN:
            raise ValueError("unknown token ID: {}".format(token_id))
        decoded.append(ID_TO_TOKEN[token_id])
    if strip_padding:
        while decoded and decoded[-1] == PAD:
            decoded.pop()
    return tuple(decoded)

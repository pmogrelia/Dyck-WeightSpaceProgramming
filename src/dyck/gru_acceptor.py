"""The shared PyTorch GRU acceptor handed between Tracks 2 and 3.

PyTorch is an optional dependency so the symbolic language utilities remain
lightweight. Install this module with ``pip install -e '.[model]'``.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from .acceptor import AcceptorExample


MODEL_FORMAT_VERSION = "dyck-acceptor-checkpoint-v1"
MODEL_ARCHITECTURE = "gru_acceptor_v1"


@dataclass(frozen=True)
class GRUAcceptorConfig:
    vocab_size: int = 7
    padding_id: int = 0
    embedding_dim: int = 32
    hidden_dim: int = 64
    num_layers: int = 1
    bidirectional: bool = False
    architecture: str = MODEL_ARCHITECTURE
    objective: str = "binary_acceptor"

    def validate(self) -> None:
        if self.architecture != MODEL_ARCHITECTURE:
            raise ValueError("unsupported architecture: {}".format(self.architecture))
        if self.objective != "binary_acceptor":
            raise ValueError("unsupported objective: {}".format(self.objective))
        if self.vocab_size != 7 or self.padding_id != 0:
            raise ValueError("model must use the frozen seven-token vocabulary")
        if min(self.embedding_dim, self.hidden_dim, self.num_layers) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.bidirectional:
            raise ValueError("the agreed primary model is unidirectional")

    @classmethod
    def from_dict(cls, value: dict) -> "GRUAcceptorConfig":
        config = cls(**value)
        config.validate()
        return config


class GRUAcceptor(nn.Module):
    """One-layer unidirectional GRU producing one validity logit per sequence."""

    def __init__(self, config: GRUAcceptorConfig = GRUAcceptorConfig()):
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
            padding_idx=config.padding_id,
        )
        self.gru = nn.GRU(
            input_size=config.embedding_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
        )
        self.classifier = nn.Linear(config.hidden_dim, 1)

    def forward(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if lengths.ndim != 1 or lengths.shape[0] != input_ids.shape[0]:
            raise ValueError("lengths must have shape [batch]")
        if bool(torch.any(lengths <= 0)):
            raise ValueError("all sequence lengths must be positive")
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, final_hidden = self.gru(packed)
        return self.classifier(final_hidden[-1]).squeeze(-1)


def collate_acceptor_batch(
    examples: Sequence[AcceptorExample], padding_id: int = 0
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return padded IDs, lengths, and float binary labels."""

    if not examples:
        raise ValueError("cannot collate an empty batch")
    lengths = torch.tensor([len(item.token_ids) for item in examples], dtype=torch.long)
    input_ids = torch.full(
        (len(examples), int(lengths.max().item())),
        padding_id,
        dtype=torch.long,
    )
    for row, item in enumerate(examples):
        input_ids[row, : len(item.token_ids)] = torch.tensor(
            item.token_ids, dtype=torch.long
        )
    labels = torch.tensor([item.label for item in examples], dtype=torch.float32)
    return input_ids, lengths, labels


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def model_contract(model: GRUAcceptor) -> dict:
    return {
        "architecture": model.config.architecture,
        "config": asdict(model.config),
        "format_version": MODEL_FORMAT_VERSION,
        "parameter_count": trainable_parameter_count(model),
        "state_shapes": {
            name: list(tensor.shape) for name, tensor in model.state_dict().items()
        },
    }


def write_model_contract(path: Path, model: GRUAcceptor) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(model_contract(model), handle, indent=2, sort_keys=True)
        handle.write("\n")

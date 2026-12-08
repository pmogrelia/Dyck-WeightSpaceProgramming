"""Paper-inspired LSTM acceptor chosen as the primary target model.

Hewitt et al. (2020) show that a learned LSTM language model for bounded Dyck
languages can use ``3 * m * ceil(log2(k)) - m`` hidden units. For Dyck-2 and
our maximum evaluated depth of eight, this gives 16 hidden units. We adapt that
memory scale to binary whole-string acceptance; we do not claim to reproduce
their generator or hand-constructed weights.
"""

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence

from .acceptor import AcceptorExample


MODEL_FORMAT_VERSION = "dyck-acceptor-checkpoint-v1"
MODEL_ARCHITECTURE = "lstm_acceptor_hewitt2020_v1"


def paper_hidden_size(bracket_types: int, maximum_depth: int) -> int:
    """Return the paper's LSTM memory bound: 3m*ceil(log2(k)) - m."""

    if bracket_types <= 1 or maximum_depth <= 0:
        raise ValueError("bracket_types must exceed one and depth must be positive")
    return 3 * maximum_depth * math.ceil(math.log2(bracket_types)) - maximum_depth


@dataclass(frozen=True)
class LSTMAcceptorConfig:
    vocab_size: int = 7
    padding_id: int = 0
    bracket_types: int = 2
    maximum_evaluated_depth: int = 8
    embedding_dim: int = 14
    hidden_dim: int = 16
    num_layers: int = 1
    bidirectional: bool = False
    architecture: str = MODEL_ARCHITECTURE
    objective: str = "binary_acceptor"
    inspiration: str = "Hewitt et al. 2020, EMNLP 2020, ACL 2020.emnlp-main.156"

    def validate(self) -> None:
        if self.architecture != MODEL_ARCHITECTURE:
            raise ValueError("unsupported architecture: {}".format(self.architecture))
        if self.objective != "binary_acceptor":
            raise ValueError("unsupported objective: {}".format(self.objective))
        if self.vocab_size != 7 or self.padding_id != 0:
            raise ValueError("model must use the frozen seven-token vocabulary")
        if self.embedding_dim != 2 * self.bracket_types + 10:
            raise ValueError("embedding_dim must follow the paper's 2k + 10 setting")
        expected_hidden = paper_hidden_size(
            self.bracket_types, self.maximum_evaluated_depth
        )
        if self.hidden_dim != expected_hidden:
            raise ValueError(
                "hidden_dim must follow the paper's bound; expected {}".format(
                    expected_hidden
                )
            )
        if self.num_layers != 1 or self.bidirectional:
            raise ValueError("the primary target is a one-layer unidirectional LSTM")

    @classmethod
    def from_dict(cls, value: dict) -> "LSTMAcceptorConfig":
        config = cls(**value)
        config.validate()
        return config


class LSTMAcceptor(nn.Module):
    """One-layer LSTM producing one validity logit per complete string."""

    def __init__(self, config: LSTMAcceptorConfig = LSTMAcceptorConfig()):
        super().__init__()
        config.validate()
        self.config = config
        self.embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim,
            padding_idx=config.padding_id,
        )
        self.lstm = nn.LSTM(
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
        _, (final_hidden, _) = self.lstm(packed)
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

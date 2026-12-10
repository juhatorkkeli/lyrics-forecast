from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class Hyperparameters:
    embedding: int = 256
    hidden: int = 512
    layers: int = 2
    dropout: float = 0.3
    vocab_size: int = 20000
    context: int = 128

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Hyperparameters":
        return cls(**data)


class LyricsLSTM(nn.Module):
    def __init__(self, hp: Hyperparameters):
        super().__init__()
        self.hp = hp
        self.embedding = nn.Embedding(hp.vocab_size, hp.embedding, padding_idx=0)
        self.lstm = nn.LSTM(
            hp.embedding,
            hp.hidden,
            hp.layers,
            batch_first=True,
            dropout=hp.dropout if hp.layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(hp.dropout)
        self.project = nn.Linear(hp.hidden, hp.embedding)
        self.output = nn.Linear(hp.embedding, hp.vocab_size)
        self.output.weight = self.embedding.weight  # tied to the embedding

    def forward(self, tokens: torch.Tensor, state=None):
        hidden, state = self.lstm(self.dropout(self.embedding(tokens)), state)
        return self.output(self.project(self.dropout(hidden))), state

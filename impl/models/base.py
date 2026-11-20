"""Common base for decoder-only causal language models."""

from __future__ import annotations

import torch
from torch import nn

from impl.config import ModelConfig


class CausalLM(nn.Module):
    """Shared base: holds the config and defines the forward contract.

    Subclasses build their submodules in __init__ and return logits of shape
    (batch, seq, vocab_size) from forward(). Submodule attribute names should
    match the checkpoint's key names, so weights load without renaming.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """input_ids: (batch, seq) int64 -> logits (batch, seq, vocab_size)."""
        raise NotImplementedError

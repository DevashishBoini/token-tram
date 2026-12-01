"""Common base for decoder-only causal language models."""

from __future__ import annotations

import torch
from torch import nn

from impl.config import ModelConfig


class CausalLM(nn.Module):
    """Shared base: holds the config and defines the forward contract.

    Subclasses build their submodules in __init__ and return logits from forward().
    Submodule attribute names should match the checkpoint's key names, so weights
    load without renaming.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int = 0) -> torch.Tensor:
        """input_ids: (batch, seq) int64 -> logits (batch, kept, vocab_size).

        logits_to_keep=0 returns every position (needed for tests and evaluation).
        logits_to_keep=n returns only the last n positions, which is all generation
        needs. Computing the rest wastes memory on the vocabulary-sized output.
        """
        raise NotImplementedError

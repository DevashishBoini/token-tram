"""Common base for decoder-only causal language models."""

from __future__ import annotations

import torch
from torch import nn

from impl.config import ModelConfig
from impl.kv_cache import KVCache


class CausalLM(nn.Module):
    """Shared base: holds the config and defines the forward contract.

    Subclasses build their submodules in __init__ and return logits from forward().
    Submodule attribute names should match the checkpoint's key names, so weights
    load without renaming.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

    def forward(
        self, input_ids: torch.Tensor, logits_to_keep: int = 0, cache: KVCache | None = None
    ) -> torch.Tensor:
        """input_ids: (batch, seq) int64 -> logits (batch, kept, vocab_size).

        logits_to_keep=0 returns every position (needed for tests and evaluation).
        logits_to_keep=n returns only the last n positions, which is all generation
        needs. Computing the rest wastes memory on the vocabulary-sized output.

        cache=None: no KV cache, so each call sees the whole sequence from position 0.
        With a cache, input_ids are only the tokens after those already cached. Their
        positions start at cache.length, and the cache grows by their count.
        """
        raise NotImplementedError

    def new_cache(self, max_len: int) -> KVCache:
        """A KV cache with room for max_len tokens (prompt plus generated)."""
        cfg = self.config
        if max_len > cfg.max_position_embeddings:
            raise ValueError(
                f"sequence of {max_len} tokens exceeds the model's {cfg.max_position_embeddings}"
            )
        param = next(self.parameters())
        return KVCache(
            num_layers=cfg.num_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            max_len=max_len,
            device=param.device,
            dtype=param.dtype,
        )

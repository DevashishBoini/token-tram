"""Common base for decoder-only causal language models."""

from __future__ import annotations

import torch
from torch import nn

from impl.config import ModelConfig
from impl.kv_cache import KVCache


class CausalLM(nn.Module):
    """Holds the config and defines the forward contract. Submodule names in a subclass should
    match the checkpoint's key names, so weights load without renaming."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int = 0,
                cache: KVCache | None = None) -> torch.Tensor:
        """input_ids: (batch, seq) -> logits (batch, kept, vocab). logits_to_keep=0 returns every
        position; n returns the last n, which is all that generation needs. With a cache, input_ids
        are only the tokens after those cached, and the cache grows by their count."""
        raise NotImplementedError

    def new_cache(self, max_len: int) -> KVCache:
        """A KV cache with room for max_len tokens."""
        cfg = self.config
        param = next(self.parameters())
        return KVCache(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, max_len, param.device, param.dtype)

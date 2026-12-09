"""Common base for decoder-only causal language models."""

from __future__ import annotations

import torch
from torch import nn

from impl.config import ModelConfig
from impl.kv_cache import Decode, KVCache, Prefill


class CausalLM(nn.Module):
    """Holds the config and defines the forward contract. Submodule names in a subclass should
    match the checkpoint's key names, so weights load without renaming."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int = 0,
                cache: Prefill | Decode | None = None, last: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids: (batch, seq) -> logits (batch, kept, vocab). logits_to_keep=0 returns every
        position, n returns the last n, and `last` (batch,) returns that position of each row. With a
        cache view, input_ids are only the tokens not yet cached."""
        raise NotImplementedError

    def new_cache(self, rows: int, max_len: int) -> KVCache:
        """A KV cache for `rows` requests of up to max_len tokens each."""
        cfg = self.config
        param = next(self.parameters())
        return KVCache(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, rows, max_len, param.device, param.dtype)

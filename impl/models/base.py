"""Common base for decoder-only causal language models."""

from __future__ import annotations

import torch
from torch import nn

from impl.config import ModelConfig
from impl.kv_cache import Paged, PagedKVCache


class CausalLM(nn.Module):
    """Holds the config and defines the forward contract. Submodule names in a subclass should
    match the checkpoint's key names, so weights load without renaming."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int = 0,
                cache: Paged | None = None, last: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids: (batch, seq) -> logits (batch, kept, vocab). logits_to_keep=0 returns every
        position and n returns the last n. With a cache view, input_ids are (tokens,), the tokens not yet
        cached, row after row, and `last` (rows,) picks the tokens to score: (rows, 1, vocab)."""
        raise NotImplementedError

    def new_cache(self, num_pages: int, page_size: int) -> PagedKVCache:
        """A KV cache of num_pages pages of page_size tokens, shared by all requests."""
        cfg = self.config
        param = next(self.parameters())
        return PagedKVCache(cfg.num_layers, cfg.num_kv_heads, cfg.head_dim, num_pages, page_size,
                            param.device, param.dtype)

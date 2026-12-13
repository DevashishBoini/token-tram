"""Qwen3 (dense) causal LM, assembled from the shared layers."""

from __future__ import annotations

import torch
from torch import nn

from impl import kernels
from impl.config import ModelConfig
from impl.kv_cache import Paged
from impl.layers import Attention, GatedMLP, RMSNorm, RotaryEmbedding

from .base import CausalLM


class Qwen3DecoderLayer(nn.Module):
    """Pre-norm transformer block: attention, then the gated MLP, each with a residual. A residual is
    added by the norm that reads the sum, so the block hands back its MLP's output not yet added."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg.hidden_size, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
                                   cfg.rms_norm_eps, qk_norm=True)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size, cfg.hidden_act)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None, *args) -> torch.Tensor:
        norm = self.input_layernorm
        hidden = kernels.add_norm(x, residual, norm.weight, norm.eps)
        norm = self.post_attention_layernorm
        return self.mlp(kernels.add_norm(x, self.self_attn(hidden, *args), norm.weight, norm.eps))


class Qwen3Model(nn.Module):
    """Embeddings, the stack of decoder layers, and the final norm."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta, cfg.max_position_embeddings)

    def forward(self, input_ids: torch.Tensor, cache: Paged | None = None) -> torch.Tensor:
        """input_ids: (batch, seq), or with a cache view the step's new tokens, (tokens,). Returns the
        same shape plus (hidden,)."""
        shape = input_ids.shape
        x = self.embed_tokens(input_ids.reshape(-1))  # (tokens, hidden)
        if cache is None:
            positions = torch.arange(shape[1], device=input_ids.device).repeat(shape[0])
        else:
            positions = cache.positions
        residual = None
        for i, layer in enumerate(self.layers):
            residual = layer(x, residual, self.rotary.cos, self.rotary.sin, positions, cache, i, shape)
        return kernels.add_norm(x, residual, self.norm.weight, self.norm.eps).view(*shape, -1)


class Qwen3ForCausalLM(CausalLM):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:  # one table both reads tokens in and scores them out
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int = 0,
                cache: Paged | None = None, last: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.model(input_ids, cache)
        if last is not None:  # one token per row: the last of each finished prompt
            hidden = hidden[last][:, None]
        elif logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return self.lm_head(hidden)

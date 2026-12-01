"""Qwen3 (dense) causal LM, assembled from the shared layers in impl.layers."""

from __future__ import annotations

import torch
from torch import nn

from impl.config import ModelConfig
from impl.kv_cache import KVCache
from impl.layers import Attention, GatedMLP, RMSNorm, RotaryEmbedding

from .base import CausalLM


### Single Transformer Block with grouped-query attention and gated MLP, plus post layernorms.
class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)  # before attention
        self.self_attn = Attention(
            hidden_size=cfg.hidden_size,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            rms_norm_eps=cfg.rms_norm_eps,
            qk_norm=True,  # Qwen3 normalizes q and k per head
        )
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = GatedMLP(cfg.hidden_size, cfg.intermediate_size, cfg.hidden_act)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        ## Pre-Norm: the input is normalized before attention and MLP, and the residual is added after.
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, layer_idx)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(nn.Module):
    """Embeddings, the stack of decoder layers, and the final norm."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta, cfg.max_position_embeddings)

    def forward(self, input_ids: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        x = self.embed_tokens(input_ids)  # (batch, seq, hidden)
        seq = input_ids.shape[1]
        offset = cache.length if cache is not None else 0  # positions continue after the cache
        positions = torch.arange(offset, offset + seq, device=input_ids.device)
        cos, sin = self.rotary(positions)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, i)
        if cache is not None:
            cache.advance(seq)  # once per call, after every layer has written its keys and values
        return self.norm(x)


class Qwen3ForCausalLM(CausalLM):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.model = Qwen3Model(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:    # Share one table for reading tokens in (embed_tokens) and scoring tokens out (lm_head).
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self, input_ids: torch.Tensor, logits_to_keep: int = 0, cache: KVCache | None = None
    ) -> torch.Tensor:
        hidden = self.model(input_ids, cache)  # (batch, seq, hidden)
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]  # score only the last n positions
        return self.lm_head(hidden)

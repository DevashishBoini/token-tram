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

    def forward_batch(self, x, cos, sin, caches: list[KVCache], layer_idx: int) -> torch.Tensor:
        x = x + self.self_attn.forward_batch(self.input_layernorm(x), cos, sin, caches, layer_idx)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward_paged_decode(self, x, cos, sin, pool, layer_idx, table, lengths, write) -> torch.Tensor:
        x = x + self.self_attn.forward_paged_decode(self.input_layernorm(x), cos, sin, pool, layer_idx,
                                                    table, lengths, write)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward_packed(self, x, cos, sin, caches, lengths, layer_idx: int) -> torch.Tensor:
        x = x + self.self_attn.forward_packed(self.input_layernorm(x), cos, sin, caches, lengths, layer_idx)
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

    def decode_batch(self, tokens: torch.Tensor, caches: list[KVCache]) -> torch.Tensor:
        """One new token for each request. tokens: (B,) ids, caches[i] for row i. -> (B, 1, hidden)."""
        x = self.embed_tokens(tokens[:, None])  # (B, 1, hidden)
        positions = torch.tensor([c.length for c in caches], device=tokens.device)  # one per row
        cos, sin = self.rotary(positions)  # (B, head_dim)
        cos, sin = cos[:, None, None, :], sin[:, None, None, :]  # broadcast over heads and seq
        for i, layer in enumerate(self.layers):
            x = layer.forward_batch(x, cos, sin, caches, i)
        for cache in caches:
            cache.advance(1)  # every row gained exactly one token
        return self.norm(x)

    def decode_paged(self, tokens: torch.Tensor, caches: list) -> torch.Tensor:
        """One new token per request, all caches in one page pool. Returns hidden (B, 1, hidden).

        Pages for the new position are taken here if the caller did not take them. The batch's slot
        table is built once; every layer reuses it.
        """
        from impl.paged_kv import batch_slot_table

        for c in caches:
            c.ensure(c.length + 1)
        pool = caches[0].pool
        table, lengths = batch_slot_table(caches)
        write = table[torch.arange(len(caches), device=tokens.device), lengths]  # each row's new slot
        x = self.embed_tokens(tokens[:, None])
        cos, sin = self.rotary(lengths)
        cos, sin = cos[:, None, None, :], sin[:, None, None, :]
        for i, layer in enumerate(self.layers):
            x = layer.forward_paged_decode(x, cos, sin, pool, i, table, lengths, write)
        for c in caches:
            c.advance(1)
        return self.norm(x)

    def prefill_packed(self, token_lists: list[torch.Tensor], caches: list[KVCache]) -> torch.Tensor:
        """Prefill several requests (or prompt chunks) in one pass.

        token_lists[i] holds the next tokens of request i; caches[i] is its cache, already
        holding the tokens before them. Returns hidden states (1, T, hidden), packed.
        """
        lengths = [int(t.shape[0]) for t in token_lists]
        device = token_lists[0].device
        x = self.embed_tokens(torch.cat(token_lists)[None])  # (1, T, hidden)
        positions = torch.cat([
            torch.arange(c.length, c.length + n, device=device) for c, n in zip(caches, lengths)
        ])  # each token's position in its own request
        cos, sin = self.rotary(positions)  # (T, head_dim)
        for i, layer in enumerate(self.layers):
            x = layer.forward_packed(x, cos, sin, caches, lengths, i)
        for cache, n in zip(caches, lengths):
            cache.advance(n)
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

    def decode_batch(self, tokens: torch.Tensor, caches: list[KVCache]) -> torch.Tensor:
        """Next-token logits for a batch of requests, one new token each: (B,) -> (B, vocab)."""
        hidden = self.model.decode_batch(tokens, caches)  # (B, 1, hidden)
        return self.lm_head(hidden)[:, 0]

    def decode_paged(self, tokens: torch.Tensor, caches: list) -> torch.Tensor:
        """Next-token logits for a decode batch whose caches are paged: (B,) -> (B, vocab)."""
        hidden = self.model.decode_paged(tokens, caches)
        return self.lm_head(hidden)[:, 0]

    def prefill_batch(
        self,
        token_lists: list[torch.Tensor],
        caches: list[KVCache],
        need_logits: list[bool] | None = None,
    ) -> torch.Tensor:
        """Prefill several requests or chunks at once.

        Returns next-token logits (its last position) for each request whose need_logits entry is
        True, in request order: shape (count, vocab). Intermediate chunks pass False, so the LM head
        runs only where a sample is needed.
        """
        hidden = self.model.prefill_packed(token_lists, caches)  # (1, T, hidden)
        if need_logits is None:
            need_logits = [True] * len(token_lists)
        ends: list[int] = []
        total = 0
        for tokens in token_lists:  # position of each request's last token in the packed sequence
            total += int(tokens.shape[0])
            ends.append(total - 1)
        picked = [end for end, need in zip(ends, need_logits) if need]
        if not picked:
            return hidden.new_zeros((0, self.lm_head.out_features))
        index = torch.tensor(picked, device=hidden.device)
        return self.lm_head(hidden[0, index])

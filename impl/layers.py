"""Building blocks shared by every decoder-only model: norm, RoPE, attention, MLP.

Each class is architecture-neutral. A model file picks which options to use
(for example `qk_norm` in Attention) instead of re-implementing the block.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from impl.kv_cache import KVCache

ACTIVATIONS = {"silu": F.silu, "gelu": F.gelu}


class RMSNorm(nn.Module):
    """Root-mean-square norm over the last dimension, computed in float32."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin tables once; forward looks them up by position."""

    def __init__(self, head_dim: int, theta: float, max_positions: int):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim))
        t = torch.arange(max_positions, dtype=torch.float32, device="cpu")
        freqs = torch.outer(t, inv_freq)
        # (max_positions, head_dim). The cat makes each frequency appear twice, so
        # the table is as wide as the head vector: apply_rope multiplies every element,
        # and rotate_half pairs element i with element i + head_dim/2. Both elements of
        # a pair must rotate by the same angle, so freqs is concatenated with itself.
        # Example with head_dim=4 and freqs=[1, 0.01]: emb row = [1, 0.01, 1, 0.01].
        # Dims 0 and 2 form pair 0, dims 1 and 3 form pair 1.
        # Contrast: the paper's interleaved layout pairs 2i with 2i+1, which needs
        # freqs.repeat_interleave(2, dim=-1) -> [1, 1, 0.01, 0.01] instead. The cat
        # here pairs i with i + d/2, so it uses cat.
        # Optimization: this cat runs once in __init__, so it costs no per-token time.
        # The table is still duplicated (2x width) and stored for every position. To avoid
        # the copy, keep cos/sin at width d/2 and do the rotation on the two halves
        # directly (see rotate_half below), or use a fused RoPE kernel.
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: (seq,) -> cos, sin each (seq, head_dim)."""
        return self.cos[positions], self.sin[positions]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)  # chunk returns views, so no copy here
    # Optimization: torch.cat allocates a new tensor for every call, in every layer, for
    # both q and k. The negation (-x2) is another copy. Avoid both by writing the result
    # into a preallocated buffer (out[..., :h] = x1 * cos_h - x2 * sin_h, etc.) or by
    # fusing RoPE into one kernel (FlashInfer, flash-attn, or torch.compile).
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (batch, heads, seq, head_dim); cos/sin: (seq, head_dim)."""
    return x * cos + rotate_half(x) * sin


def naive_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention written out step by step, as a reference for the fused kernel.

    q, k, v: (batch, heads, seq, head_dim), with the same number of heads.
    Computes softmax(q k^T / sqrt(d) + causal mask) v. It materializes the full
    (seq, seq) score matrix per head, so it is slow and memory-hungry, but easy to read.
    Gives the same result as F.scaled_dot_product_attention(..., is_causal=True).
    """
    seq = q.shape[-2]
    scores = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)  # (b, h, seq, seq)
    allowed = torch.ones(seq, seq, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~allowed, float("-inf"))  # no looking at future tokens
    weights = torch.softmax(scores.float(), dim=-1).to(v.dtype)  # rows sum to 1
    return weights @ v  # weighted mix of the values


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, offset: int) -> torch.Tensor:
    """Attention for new queries against all keys so far (cached ones included).

    q: (b, heads, num_new, d) for the positions offset..offset+num_new-1.
    k, v: (b, kv_heads, num_keys, d), with num_keys = offset + num_new. kv_heads divides heads.
    enable_gqa=True makes the kernel map query head h to KV head h // (heads // kv_heads),
    so each KV head serves its group of query heads. No expanded copy is written here.

    Memory: q, k and v are not (seq, seq); only the score matrix would be. Whether future positions
    are skipped depends on the kernel SDPA picks: a FlashAttention kernel can skip them for is_causal,
    while a custom mask (chunked prefill, paged decode) is applied to computed scores.

    Query i (at position offset+i) may see keys 0..offset+i. Three cases:

      offset == 0             prefill, empty cache (or no cache at all).
                              The new tokens are the only keys, so an ordinary causal
                              mask (is_causal) is enough.
      num_new == 1            decode step. The single new token is the last position,
                              so it may see every key. No mask needed.
      otherwise (offset > 0)  chunked prefill: a later chunk of a long prompt, after
                              earlier chunks are cached. Each new token sees the whole
                              cache plus the new tokens before it, so the mask is
                              causal but shifted right by `offset`.
    """
    num_new, num_keys = q.shape[2], k.shape[2]
    if offset == 0:  # prefill, empty cache: causal over the new tokens
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    if num_new == 1:  # decode: one query, sees all keys
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    # Chunked prefill. tril(diagonal=offset) keeps entry (i, j) when j <= i + offset:
    # query i sees keys up to its own position. True = allowed, as SDPA expects.
    mask = torch.ones(num_new, num_keys, dtype=torch.bool, device=q.device).tril(diagonal=offset)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)


class Attention(nn.Module):
    """Grouped-query self-attention. Reads and writes the KV cache when one is given."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert num_heads % num_kv_heads == 0, "num_heads must be a multiple of num_kv_heads"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

        # Per-head norm on q and k before RoPE (Qwen3 uses it; Llama does not).
        self.q_norm = RMSNorm(head_dim, rms_norm_eps) if qk_norm else None
        self.k_norm = RMSNorm(head_dim, rms_norm_eps) if qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: KVCache | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """x: (b, s, hidden). cos/sin cover the positions of x (starting at cache.length).

        With a cache, this step's keys and values are stored and attention runs over
        everything cached. Only num_kv_heads heads are stored; the kernel shares each
        KV head across its query heads (enable_gqa), so no expanded copy is made.
        """
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b, s, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, s, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (b, heads, s, head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if cache is None:
            offset = 0
            keys, values = k, v
        else:
            offset = cache.length
            keys, values = cache.update(layer_idx, k, v)

        out = attend(q, keys, values, offset)
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.o_proj(out)


    def forward_batch(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        caches: list[KVCache],
        layer_idx: int,
    ) -> torch.Tensor:
        """Decode step for a batch of requests, one new token each (continuous batching).

        x: (B, 1, hidden), one row per request. cos/sin: (B, 1, 1, head_dim), each row at
        its own position (the request's cache length). caches[i] belongs to row i.

        The projections and the MLP run once over all B rows, which is where batching
        saves time. Attention is per row: each row writes its key and value into its own
        cache and attends over it, because the requests have different lengths.
        """
        b = x.shape[0]
        q = self.q_proj(x).view(b, 1, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b, 1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, 1, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, heads, 1, head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        outs = []
        for i, cache in enumerate(caches):
            offset = cache.length  # this row's position: where its new token goes
            keys, values = cache.update(layer_idx, k[i : i + 1], v[i : i + 1])
            outs.append(attend(q[i : i + 1], keys, values, offset))
        out = torch.cat(outs, dim=0)  # (B, heads, 1, head_dim)
        out = out.transpose(1, 2).reshape(b, 1, self.num_heads * self.head_dim)
        return self.o_proj(out)


    def forward_packed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        caches: list[KVCache],
        lengths: list[int],
        layer_idx: int,
    ) -> torch.Tensor:
        """Prefill for several requests (or prompt chunks) packed into one sequence.

        x: (1, T, hidden), where T = sum(lengths). Request i owns the next lengths[i] positions.
        cos/sin: (T, head_dim), each position at its own offset (the request's cache length
        plus its index in the chunk). caches[i] stores request i's keys and values.

        The projections and MLP run once over all T tokens. Attention is per segment, since
        each segment attends only to its own request's cache.
        """
        _, t, _ = x.shape
        q = self.q_proj(x).view(1, t, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(1, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(1, t, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))  # (1, heads, T, head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        outs = []
        start = 0
        for cache, n in zip(caches, lengths):
            offset = cache.length  # where this segment starts in its request
            seg = slice(start, start + n)
            keys, values = cache.update(layer_idx, k[:, :, seg], v[:, :, seg])
            outs.append(attend(q[:, :, seg], keys, values, offset))
            start += n
        out = torch.cat(outs, dim=2)  # (1, heads, T, head_dim)
        out = out.transpose(1, 2).reshape(1, t, self.num_heads * self.head_dim)
        return self.o_proj(out)


    def forward_paged_decode(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pool,
        layer_idx: int,
        table: torch.Tensor,
        lengths: torch.Tensor,
        write: torch.Tensor,
    ) -> torch.Tensor:
        """Decode step for a batch whose caches live in a page pool, one new token per row.

        table: (B, cap) slot ids per row (padded), lengths: (B,) positions already stored,
        write: (B,) the slot each row's new token goes to. One scatter writes the batch, one gather
        reads it, and one attention call covers every row. The padding is masked out.
        """
        b = x.shape[0]
        q = self.q_proj(x).view(b, 1, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(b, 1, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, 1, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # (B, heads, 1, head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        pool.k[layer_idx][write] = k[:, :, 0, :]  # (B, kv_heads, head_dim)
        pool.v[layer_idx][write] = v[:, :, 0, :]
        keys = pool.k[layer_idx][table].permute(0, 2, 1, 3)  # (B, kv_heads, cap, head_dim)
        values = pool.v[layer_idx][table].permute(0, 2, 1, 3)
        cap = table.shape[1]
        allowed = torch.arange(cap, device=x.device)[None, :] <= lengths[:, None]  # (B, cap); the new token included
        out = F.scaled_dot_product_attention(q, keys, values, attn_mask=allowed[:, None, None, :],
                                             enable_gqa=True)
        out = out.transpose(1, 2).reshape(b, 1, self.num_heads * self.head_dim)
        return self.o_proj(out)


class GatedMLP(nn.Module):
    """SwiGLU-style MLP: down(act(gate(x)) * up(x))."""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "silu"):
        super().__init__()
        if hidden_act not in ACTIVATIONS:
            raise ValueError(f"unsupported activation {hidden_act!r}")
        self.act = ACTIVATIONS[hidden_act]
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))

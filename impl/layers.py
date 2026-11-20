"""Building blocks shared by every decoder-only model: norm, RoPE, attention, MLP.

Each class is architecture-neutral. A model file picks which options to use
(for example `qk_norm` in Attention) instead of re-implementing the block.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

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
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(max_positions, dtype=torch.float32)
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


class Attention(nn.Module):
    """Grouped-query self-attention over the whole sequence (no KV cache yet)."""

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

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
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

        # Each KV head serves a group of query heads: head i uses KV head i // group.
        group = self.num_heads // self.num_kv_heads
        # Optimization: repeat_interleave materializes `group` copies of k and v on every
        # call, which doubles their memory for Qwen3 (2 query heads per KV head). That
        # cancels the memory saving GQA is meant to give. Avoid it with
        # F.scaled_dot_product_attention(..., enable_gqa=True) (PyTorch >= 2.5), which
        # shares KV heads internally. Also, once a KV cache exists, only the
        # num_kv_heads heads should be stored; expanding them at attention time
        # would wipe out the cache savings.
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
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

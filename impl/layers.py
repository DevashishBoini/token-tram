"""Building blocks shared by decoder-only models: norm, RoPE, attention, MLP."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from impl import kernels
from impl.kv_cache import Paged


def fuse(*linears: nn.Linear) -> torch.Tensor:
    """The weights of several projections of one input as one matrix, so that they are one
    multiplication. Each projection keeps its weight as a view of its part."""
    weight = torch.cat([linear.weight.detach() for linear in linears])
    at = 0
    for linear in linears:
        linear.weight.data = weight[at:at + linear.out_features]
        at += linear.out_features
    return weight


class RMSNorm(nn.Module):
    """Holds the weight of a root-mean-square norm; the kernels do the work."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return kernels.rms_norm(x, self.weight, self.eps)

class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin tables once; forward looks them up by position."""

    def __init__(self, head_dim: int, theta: float, max_positions: int):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device="cpu") / head_dim))
        freqs = torch.outer(torch.arange(max_positions, dtype=torch.float32, device="cpu"), inv_freq)
        # rotate_half pairs element i with element i + head_dim/2, and both must turn by the same
        # angle, so the frequencies are concatenated with themselves
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: any shape -> cos, sin each of that shape plus (head_dim,)."""
        return self.cos[positions], self.sin[positions]


class Attention(nn.Module):
    """Causal grouped-query self-attention. With a KV cache view, the input is only the tokens not
    yet cached: for each row of the batch, a piece of its prompt or one token to decode."""

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int,
                 rms_norm_eps: float, qk_norm: bool = False):
        super().__init__()
        assert num_heads % num_kv_heads == 0, "num_heads must be a multiple of num_kv_heads"
        assert qk_norm, "the kernels norm q and k"
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        # per-head norm on q and k before RoPE (Qwen3 has it)
        self.q_norm = RMSNorm(head_dim, rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, rms_norm_eps)
        self._qkv = None

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor,
                cache: Paged | None = None, layer_idx: int = 0, shape: tuple[int, int] = (1, 0)) -> torch.Tensor:
        """x: (tokens, hidden). cos/sin: the rotary tables, (positions, head_dim). positions: (tokens,).
        Without a cache the tokens are whole sequences, `shape` = (batch, seq)."""
        if self._qkv is None:  # not in __init__: the weights are loaded, and moved, after it
            self._qkv = fuse(self.q_proj, self.k_proj, self.v_proj)
        heads = self.num_heads + 2 * self.num_kv_heads
        qkv = F.linear(x, self._qkv).view(len(x), heads, self.head_dim)
        if cache is not None:  # stores k and v, then attends over everything cached, this input included
            store = cache.cache
            q = kernels.prepare(qkv, self.q_norm.weight, self.k_norm.weight, cos, sin, positions, cache.write,
                                store.k[layer_idx], store.v[layer_idx], self.num_heads, self.q_norm.eps)
            out = kernels.attend(q, store.k[layer_idx], store.v[layer_idx], cache.table, cache.blocks,
                                 store.page_size)
        else:
            q, k, v = qkv.split([self.num_heads, self.num_kv_heads, self.num_kv_heads], dim=1)
            cos, sin = cos[positions][:, None], sin[positions][:, None]
            q, k = kernels.rotate(self.q_norm(q), cos, sin), kernels.rotate(self.k_norm(k), cos, sin)
            q, k, v = (t.reshape(*shape, -1, self.head_dim).transpose(1, 2) for t in (q, k, v))
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            out = out.transpose(1, 2).reshape(len(x), self.num_heads, self.head_dim)
        return self.o_proj(out.reshape(len(x), self.num_heads * self.head_dim))


class GatedMLP(nn.Module):
    """SwiGLU-style MLP: down(silu(gate(x)) * up(x))."""

    def __init__(self, hidden_size: int, intermediate_size: int, hidden_act: str = "silu"):
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(f"unsupported activation {hidden_act!r}")
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self._gate_up = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._gate_up is None:
            self._gate_up = fuse(self.gate_proj, self.up_proj)
        return self.down_proj(kernels.silu_mul(F.linear(x, self._gate_up)))

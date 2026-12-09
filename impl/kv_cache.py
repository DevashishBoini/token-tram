"""KV cache for a batch: the keys and values of every token so far, one row per request.

One preallocated buffer per layer, (rows, kv_heads, max_len, head_dim), so nothing is reallocated
while serving. Only the key-value heads are stored (grouped-query attention). A step reads and
writes it through one of two views: Prefill for whole prompts, Decode for one token per row. The
engine keeps each row's length; the cache itself holds only the tensors.
"""

from __future__ import annotations

import torch


class KVCache:
    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, rows: int, max_len: int,
                 device: torch.device | str, dtype: torch.dtype):
        shape = (rows, num_kv_heads, max_len, head_dim)
        # zeros, not empty: a masked cell is still multiplied, and a NaN left in memory would spread
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.rows, self.max_len = rows, max_len

    def move(self, source: int, target: int, length: int) -> None:
        """Copy the first `length` tokens of one row onto another."""
        for tensor in self.k + self.v:
            tensor[target, :, :length] = tensor[source, :, :length]

    def nbytes(self) -> int:
        """Bytes reserved by the buffers: the full capacity, not only the filled part."""
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


class Prefill:
    """Whole prompts for a run of rows from `first`, padded on the right to one width. Attention is
    causal, so no real token ever sees the padding after it; its cache entries are overwritten later."""

    mask, causal = None, True

    def __init__(self, cache: KVCache, first: int, count: int, width: int, device: torch.device | str):
        if first + count > cache.rows or width > cache.max_len:
            raise ValueError(f"KV cache is full: {first + count} x {width}, "
                             f"capacity {cache.rows} x {cache.max_len}")
        self.cache, self.rows, self.width = cache, slice(first, first + count), width
        self.positions = torch.arange(width, device=device)[None]  # (1, width), shared by the rows

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.cache.k[layer][self.rows, :, :self.width] = k
        self.cache.v[layer][self.rows, :, :self.width] = v
        return k, v


class Decode:
    """One new token for each of rows 0..n-1; lengths[i] is how many tokens row i has cached."""

    causal = False

    def __init__(self, cache: KVCache, lengths: list[int], device: torch.device | str):
        longest = max(lengths) + 1
        if len(lengths) > cache.rows or longest > cache.max_len:
            raise ValueError(f"KV cache is full: {len(lengths)} x {longest}, "
                             f"capacity {cache.rows} x {cache.max_len}")
        self.cache, self.longest = cache, longest
        self.rows = torch.arange(len(lengths), device=device)
        self.positions = torch.tensor(lengths, device=device)[:, None]  # (rows, 1)
        self.at = lengths[0] if min(lengths) + 1 == longest else None  # one position for every row
        self.mask = None  # rows of equal length may see every key
        if self.at is None:  # shorter rows must not see what lies past their end
            keys = torch.arange(longest, device=device)
            self.mask = (keys <= self.positions)[:, None, None, :]  # (rows, 1, 1, keys)

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(self.rows)
        if self.at is not None:  # a plain slice write is much cheaper than writing by index
            self.cache.k[layer][:n, :, self.at:self.longest] = k
            self.cache.v[layer][:n, :, self.at:self.longest] = v
        else:
            at = self.positions[:, 0]
            self.cache.k[layer][self.rows, :, at] = k[:, :, 0]
            self.cache.v[layer][self.rows, :, at] = v[:, :, 0]
        return self.cache.k[layer][:n, :, :self.longest], self.cache.v[layer][:n, :, :self.longest]

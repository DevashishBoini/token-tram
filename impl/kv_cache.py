"""KV cache: the keys and values of every token so far, so each step computes only the new token.

One preallocated buffer per layer, sized for the longest sequence the request can reach (prompt
plus max output), so nothing is reallocated while decoding. Only the key-value heads are stored
(grouped-query attention), so a token costs 2 * layers * kv_heads * head_dim values.
"""

from __future__ import annotations

import torch


class KVCache:
    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, max_len: int,
                 device: torch.device | str, dtype: torch.dtype):
        shape = (1, num_kv_heads, max_len, head_dim)
        self.k = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.max_len = max_len
        self.length = 0  # tokens stored so far; the next token goes to this position

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store this step's keys and values for one layer. k, v: (1, kv_heads, new, head_dim).
        Returns views of everything stored, the new ones included. advance() once all layers are in."""
        end = self.length + k.shape[2]
        if end > self.max_len:
            raise ValueError(f"KV cache is full: {end} tokens, capacity {self.max_len}")
        self.k[layer][:, :, self.length:end] = k
        self.v[layer][:, :, self.length:end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def advance(self, n: int) -> None:
        self.length += n

    def nbytes(self) -> int:
        """Bytes reserved by the buffers: the full capacity, not only the filled part."""
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

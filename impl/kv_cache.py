"""Paged KV cache: the keys and values of every token so far, in fixed-size pages shared by all requests.

One preallocated buffer per layer, (kv_heads, slots, head_dim), cut into pages of `page_size` slots.
A request owns a list of pages (its block table), taken from a free list as it grows and given back
when it ends, so memory is spent on the tokens a request has, not on the longest one it might reach.
Page 0 is never handed out: it is the scratch page that padding reads from and writes to.

A step reads and writes the cache through one view, Paged: for each request in the batch, the pages
it owns, how many of its tokens are cached, and how many new ones the step adds. Prefill, a later
piece of a prompt and decode are the same thing at different counts.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from impl import paged_attention


def to_device(data: list, device: torch.device | str, dtype: torch.dtype = torch.long) -> torch.Tensor:
    """A tensor on `device` from Python numbers, without waiting for the GPU. torch.tensor(data,
    device="cuda") returns only once the GPU has finished all the work launched before it, which would
    undo the overlap of one step with the next; a copy from pinned memory is simply queued."""
    if torch.device(device).type != "cuda":
        return torch.tensor(data, dtype=dtype, device=device)
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


class PagedKVCache:
    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, num_pages: int, page_size: int,
                 device: torch.device | str, dtype: torch.dtype):
        if num_pages < 2:
            raise ValueError("a cache needs the scratch page and at least one page to hand out")
        shape = (num_kv_heads, num_pages * page_size, head_dim)
        # zeros, not empty: a masked cell is still multiplied, and a NaN left in memory would spread
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.num_pages, self.page_size = num_pages, page_size
        self.free = list(range(num_pages - 1, 0, -1))  # popped from the end: lowest page first

    def free_count(self) -> int:
        return len(self.free)

    def take(self, n: int) -> list[int]:
        if n > len(self.free):
            raise ValueError(f"KV cache is full: {n} pages wanted, {len(self.free)} free")
        return [self.free.pop() for _ in range(n)]

    def give(self, pages: list[int]) -> None:
        self.free.extend(pages)

    def nbytes(self) -> int:
        """Bytes reserved by the buffers: the full capacity, not only the filled part."""
        return sum(t.numel() * t.element_size() for t in self.k + self.v)


class Paged:
    """One step's batch. Row i has cached[i] tokens in pages[i] and takes counts[i] new tokens, padded
    on the right to the widest. A new token sees every cached token of its row and the new ones before
    it; the padding is written to slots nothing reads (the row's own unused slots, or the scratch page)."""

    def __init__(self, cache: PagedKVCache, pages: list[list[int]], cached: list[int], counts: list[int],
                 device: torch.device | str):
        size, width = cache.page_size, max(counts)
        longest = max(c + n for c, n in zip(cached, counts))
        for table, c, n in zip(pages, cached, counts):
            if len(table) * size < c + n:
                raise ValueError(f"row holds {len(table)} pages, too few for {c + n} tokens")
        cols = max(-(-(max(cached) + width) // size), *(len(t) for t in pages))
        table = to_device([t + [0] * (cols - len(t)) for t in pages], device)  # (rows, pages), padded with
        # the scratch page
        self.cache = cache
        self.decode = max(counts) == 1 and paged_attention.available(device)  # the kernel reads the pages itself
        self.table = table.int()
        self.lengths = to_device(cached, device, torch.int32) + 1
        self.positions = to_device(cached, device)[:, None] + torch.arange(width, device=device)
        self.write = (table.gather(1, self.positions // size) * size + self.positions % size).flatten()
        span = -(-longest // size)
        self.rows, self.read = len(pages), table[:, :span].flatten()  # whole pages are read, not single slots
        keys = torch.arange(span * size, device=device)  # the last page may be partly empty: masked
        self.mask = (keys <= self.positions[:, :, None])[:, None]  # (rows, 1, width, keys)

    def attend(self, layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """q: (rows, heads, width, head_dim); k, v: (rows, kv_heads, width, head_dim), the new tokens'.
        Store k and v, and attend over all the keys and values of each row."""
        heads, dim = k.shape[1], k.shape[3]
        self.cache.k[layer][:, self.write] = k.transpose(0, 1).reshape(heads, -1, dim)
        self.cache.v[layer][:, self.write] = v.transpose(0, 1).reshape(heads, -1, dim)
        if self.decode:
            out = paged_attention.decode_attention(q.reshape(len(q), -1, dim), self.cache.k[layer],
                                                   self.cache.v[layer], self.table, self.lengths,
                                                   self.cache.page_size)
            return out.view_as(q)
        # enable_gqa: the kernel shares each KV head among its query heads, with no expanded copy
        return F.scaled_dot_product_attention(q, self._read(self.cache.k[layer]), self._read(self.cache.v[layer]),
                                              attn_mask=self.mask, enable_gqa=True)

    def _read(self, buffer: torch.Tensor) -> torch.Tensor:
        """(rows, kv_heads, keys, head_dim): the rows' pages, in order, copied page by page."""
        heads, dim = buffer.shape[0], buffer.shape[2]
        pages = buffer.view(heads, -1, self.cache.page_size, dim).index_select(1, self.read)  # (heads, rows * span, size, dim)
        return pages.view(heads, self.rows, -1, dim).transpose(0, 1)

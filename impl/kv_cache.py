"""Paged KV cache: the keys and values of every token so far, in fixed-size pages shared by all requests.

One preallocated buffer per layer, (kv_heads, slots, head_dim), cut into pages of `page_size` slots.
A request owns a list of pages (its block table), taken from a free list as it grows and given back
when it ends, so memory is spent on the tokens a request has, not on the longest one it might reach.
Page 0 is never handed out: it is the scratch page that padding reads from and writes to.

A step reads and writes the cache through one view, Paged: for each request in the batch, the pages
it owns, how many of its tokens are cached, and how many new ones the step adds. The new tokens of all
requests lie one after another, with no padding, so prefill, a later piece of a prompt and decode are
the same thing at different counts, and one step can hold any mix of them.
"""

from __future__ import annotations

import torch

from impl import kernels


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
    """One step's batch. Row i has cached[i] tokens in pages[i] and takes counts[i] new tokens. The step's
    tokens are the rows' new tokens, row after row. A new token sees every cached token of its row and the
    new ones before it."""

    def __init__(self, cache: PagedKVCache, pages: list[list[int]], cached: list[int], counts: list[int],
                 device: torch.device | str):
        size = cache.page_size
        for table, c, n in zip(pages, cached, counts):
            if len(table) * size < c + n:
                raise ValueError(f"row holds {len(table)} pages, too few for {c + n} tokens")
        cols = max(len(t) for t in pages)
        self.cache = cache
        self.table = to_device([t + [0] * (cols - len(t)) for t in pages], device, torch.int32)
        write, positions, single, several, first = [], [], [], [], 0
        for row, (table, c, n) in enumerate(zip(pages, cached, counts)):
            positions.extend(range(c, c + n))
            write.extend(table[p // size] * size + p % size for p in range(c, c + n))
            if n == 1:  # decode
                single.append((row, first, 1, c))
            else:
                several.extend((row, first + at, min(kernels.QUERIES, n - at), c + at)
                               for at in range(0, n, kernels.QUERIES))
            first += n
        self.write = to_device(write, device)
        self.positions = to_device(positions, device)
        self.blocks = [(to_device(blocks, device, torch.int32), most)
                       for blocks, most in ((single, 1), (several, kernels.QUERIES)) if blocks]

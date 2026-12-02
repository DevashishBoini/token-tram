"""Paged KV cache: one pool of fixed-size pages per model, and a block table per request.

The pool holds `num_pages` pages of `page_size` token positions, for every layer. A request's
positions are mapped to pages by its block table (`PagedCache.pages`): position p lives in page
`pages[p // page_size]`, at offset `p % page_size`. Pages are handed out as a request's sequence
grows, and returned to the pool when the request ends, so memory follows the tokens actually
stored rather than a reservation made up front.

Reads gather a request's keys and values from its pages before attention. PagedAttention reads
pages in place inside the kernel; this module does the gather with indexing, which copies the
history each step. The two give the same result. The copy is the price of not having that kernel.
"""

from __future__ import annotations

import torch


class PoolExhausted(RuntimeError):
    """No free page is left. Admission reserves whole pages, so this means a reservation was broken."""


class PagePool:
    def __init__(self, num_layers: int, num_kv_heads: int, head_dim: int, num_pages: int,
                 page_size: int, device: torch.device | str, dtype: torch.dtype):
        slots = num_pages * page_size
        self.k = [torch.empty(slots, num_kv_heads, head_dim, device=device, dtype=dtype)
                  for _ in range(num_layers)]
        self.v = [torch.empty(slots, num_kv_heads, head_dim, device=device, dtype=dtype)
                  for _ in range(num_layers)]
        self.page_size = page_size
        self.num_pages = num_pages
        self.device = device
        self._free: list[int] = list(range(num_pages))

    @property
    def free_pages(self) -> int:
        return len(self._free)

    @property
    def used_pages(self) -> int:
        return self.num_pages - len(self._free)

    def alloc(self, n: int) -> list[int]:
        if n > len(self._free):
            raise PoolExhausted(f"needs {n} page(s), {len(self._free)} free")
        return [self._free.pop() for _ in range(n)]

    def free(self, pages: list[int]) -> None:
        self._free.extend(pages)

    def new_cache(self) -> PagedCache:
        return PagedCache(self)


class PagedCache:
    """One request's view of the pool. Same interface as KVCache: length, update, advance."""

    def __init__(self, pool: PagePool):
        self.pool = pool
        self.pages: list[int] = []  # the block table: logical page i is physical page pages[i]
        self.length = 0  # token positions stored so far

    def _ensure(self, end: int) -> None:
        """Allocate pages until positions 0..end-1 have a home."""
        needed = -(-end // self.pool.page_size) - len(self.pages)  # ceil division
        if needed > 0:
            self.pages += self.pool.alloc(needed)

    def _slots(self, start: int, end: int) -> torch.Tensor:
        """Pool slot of each position in [start, end): page * page_size + offset."""
        ps = self.pool.page_size
        pos = torch.arange(start, end, device=self.pool.device)
        table = torch.tensor(self.pages, device=self.pool.device)
        return table[pos // ps] * ps + pos % ps

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store this step's keys and values for one layer. Returns all keys and values so far,
        as (1, kv_heads, length + new, head_dim), the layout attention expects.

        k, v: (1, kv_heads, new, head_dim). Call advance() once every layer has been updated.
        """
        new = k.shape[2]
        end = self.length + new
        self._ensure(end)
        write = self._slots(self.length, end)
        self.pool.k[layer][write] = k[0].transpose(0, 1)  # (new, kv_heads, head_dim)
        self.pool.v[layer][write] = v[0].transpose(0, 1)
        read = self._slots(0, end)
        keys = self.pool.k[layer][read].transpose(0, 1).unsqueeze(0)
        values = self.pool.v[layer][read].transpose(0, 1).unsqueeze(0)
        return keys, values

    def advance(self, n: int) -> None:
        self.length += n

    def free(self) -> None:
        """Return all of this request's pages to the pool."""
        self.pool.free(self.pages)
        self.pages = []
        self.length = 0

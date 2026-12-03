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
        # Zeros, not torch.empty: a batched read gathers padding and the unwritten tail of a page, and
        # attention masks them with weight 0. Zero times leftover NaN or inf memory is still NaN.
        self.k = [torch.zeros(slots, num_kv_heads, head_dim, device=device, dtype=dtype)
                  for _ in range(num_layers)]
        self.v = [torch.zeros(slots, num_kv_heads, head_dim, device=device, dtype=dtype)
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
        # The first `shared` pages belong to the prefix cache (impl/radix_cache.py), not to this request.
        # They are full, never written here, and not freed here.
        self.shared = 0
        # Pool slot of every position this cache owns, kept on the device and extended once per page.
        # Reads and writes index the pool with it, so no index is rebuilt per layer or per step.
        self.slot_ids = torch.empty(0, dtype=torch.long, device=pool.device)

    def _slots(self, pages: list[int]) -> torch.Tensor:
        ps = self.pool.page_size
        base = torch.tensor(pages, dtype=torch.long, device=self.pool.device) * ps
        return (base[:, None] + torch.arange(ps, device=self.pool.device)[None, :]).reshape(-1)

    def adopt(self, pages: list[int]) -> None:
        """Start from cached pages: their positions are already stored, so this cache begins after them."""
        assert not self.pages and self.length == 0
        self.pages = list(pages)
        self.shared = len(pages)
        self.length = len(pages) * self.pool.page_size
        self.slot_ids = self._slots(self.pages)

    def share(self, pages: list[int], unused: list[int]) -> None:
        """Hand the first len(pages) pages to the prefix cache. `pages` are the tree's pages for those
        positions, which replace this cache's own where the tree already had the same tokens; `unused`
        are this cache's pages that the tree did not take, and return to the pool."""
        self.pages[:len(pages)] = pages
        self.shared = max(self.shared, len(pages))
        self.pool.free(unused)
        self.slot_ids = self._slots(self.pages)

    def pages_needed(self, end: int) -> int:
        """Pages this cache still needs before positions 0..end-1 have a home."""
        return max(0, -(-end // self.pool.page_size) - len(self.pages))  # ceil division

    def ensure(self, end: int) -> None:
        """Allocate pages until positions 0..end-1 have a home."""
        needed = self.pages_needed(end)
        if needed:
            new = self.pool.alloc(needed)
            self.pages += new
            self.slot_ids = torch.cat([self.slot_ids, self._slots(new)])

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store this step's keys and values for one layer. Returns all keys and values so far,
        as (1, kv_heads, length + new, head_dim), the layout attention expects.

        k, v: (1, kv_heads, new, head_dim). Call advance() once every layer has been updated.
        """
        new = k.shape[2]
        end = self.length + new
        self.ensure(end)
        write = self.slot_ids[self.length:end]
        self.pool.k[layer][write] = k[0].transpose(0, 1)  # (new, kv_heads, head_dim)
        self.pool.v[layer][write] = v[0].transpose(0, 1)
        read = self.slot_ids[:end]
        keys = self.pool.k[layer][read].transpose(0, 1).unsqueeze(0)
        values = self.pool.v[layer][read].transpose(0, 1).unsqueeze(0)
        return keys, values

    def advance(self, n: int) -> None:
        self.length += n

    def free(self) -> None:
        """Return this request's own pages to the pool. Shared pages stay with the prefix cache."""
        self.pool.free(self.pages[self.shared:])
        self.pages = []
        self.shared = 0
        self.length = 0
        self.slot_ids = torch.empty(0, dtype=torch.long, device=self.pool.device)


def batch_slot_table(caches: list[PagedCache]) -> tuple[torch.Tensor, torch.Tensor]:
    """One table for a decode batch: (B, cap) slot ids, padded with 0, and (B,) current lengths.

    Built once per step on the device. Every position a row will write must already have a page
    (cache.pages_needed(cache.length + 1) == 0), so the write slot is inside the table.
    """
    table = torch.nn.utils.rnn.pad_sequence([c.slot_ids for c in caches], batch_first=True)
    lengths = torch.tensor([c.length for c in caches], dtype=torch.long, device=caches[0].pool.device)
    return table, lengths

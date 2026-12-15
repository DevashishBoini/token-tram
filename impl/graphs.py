"""CUDA graphs for the rows that take one token: record the GPU work of a step once, then replay it.

A step still spends CPU time launching its kernels one by one. A CUDA graph holds that list of launches,
so a replay is one launch. A graph has fixed shapes and reads fixed memory, so there is one per batch
size in `sizes`: a step is padded up to the next of them, and its inputs are copied into buffers the
graphs read. A padding row is one token at position 0 on the scratch page (page 0), which nothing reads.

A graph is used for a step in which every row takes one token: decoding requests (and the odd last piece
of a prompt). Longer prompt pieces have no fixed shape, so a step that holds one runs without a graph:
running the other rows from a graph beside it would make two passes of one step. On a machine without a GPU the padded step runs as it is,
which is how the tests reach this code.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from impl.kv_cache import PagedKVCache, to_device


def batch_sizes(max_batch: int) -> list[int]:
    """1, 2, 4, ... below max_batch, and max_batch itself."""
    sizes = [1]
    while sizes[-1] * 2 < max_batch:
        sizes.append(sizes[-1] * 2)
    return sizes + [max_batch] if max_batch > 1 else sizes


class DecodeGraphs:
    def __init__(self, model: nn.Module, cache: PagedKVCache, max_batch: int, max_pages: int,
                 device: torch.device | str):
        self.model, self.cache, self.device = model, cache, device
        self.sizes = batch_sizes(max_batch)
        self.cuda = torch.device(device).type == "cuda"
        rows = self.sizes[-1]
        self.ids = torch.zeros(rows, dtype=torch.long, device=device)
        self.positions = torch.zeros(rows, dtype=torch.long, device=device)
        self.write = torch.zeros(rows, dtype=torch.long, device=device)
        self.table = torch.zeros((rows, max_pages), dtype=torch.int32, device=device)
        # a block for each row: row, where its token is in the step, one token, its position
        self.blocks = torch.zeros((rows, 4), dtype=torch.int32, device=device)
        self.blocks[:, 0] = self.blocks[:, 1] = torch.arange(rows, dtype=torch.int32, device=device)
        self.blocks[:, 2] = 1
        self.last = torch.arange(rows, device=device)
        self._graphs: dict[int, tuple[object, torch.Tensor]] = {}
        if self.cuda:
            self._capture()

    def _step(self, size: int) -> torch.Tensor:
        view = SimpleNamespace(cache=self.cache, table=self.table[:size], write=self.write[:size],
                               positions=self.positions[:size], blocks=[(self.blocks[:size], 1)])
        return self.model(self.ids[:size], cache=view, last=self.last[:size])[:, 0]

    def _capture(self) -> None:
        pool = torch.cuda.graph_pool_handle()
        for size in reversed(self.sizes):  # the largest first: the others fit in its memory
            self._step(size)  # compiles the kernels, which cannot happen while recording
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                logits = self._step(size)
            self._graphs[size] = graph, logits

    def run(self, ids: torch.Tensor, pages: list[list[int]], positions: list[int]) -> torch.Tensor:
        """One token for each row: ids (rows,) on the device, row i holding pages[i] and adding the token
        at positions[i]. Returns the logits, (rows, vocab). They are overwritten by the next replay."""
        rows = len(pages)
        size = next(s for s in self.sizes if s >= rows)
        page = self.cache.page_size
        width = max(len(t) for t in pages)
        pad = size - rows
        table = [t + [0] * (width - len(t)) for t in pages] + [[0] * width] * pad
        write = [t[p // page] * page + p % page for t, p in zip(pages, positions)] + [0] * pad
        positions = positions + [0] * pad
        self.ids[:size] = 0
        self.ids[:rows] = ids
        self.table[:size, :width] = to_device(table, self.device, torch.int32)
        self.write[:size] = to_device(write, self.device)
        self.positions[:size] = to_device(positions, self.device)
        self.blocks[:size, 3] = to_device(positions, self.device, torch.int32)
        if not self.cuda:
            return self._step(size)[:rows]
        graph, logits = self._graphs[size]
        graph.replay()
        return logits[:rows]

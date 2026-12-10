"""Attention for one new token per request, reading the KV cache page by page where it lies.

Without this, a decode step first copies every request's pages into one contiguous tensor and then
attends over the copy: the whole KV cache is read, written and read again. Here each program takes one
request and one KV head, walks that request's block table, and keeps a running softmax (flash-decoding
style), so the cache is read once and nothing is copied. Written in Triton; the same result as the
gather-and-attend path in Paged.attend, which prefill pieces still use.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only machines: Paged falls back to gather-and-attend
    triton = None

BLOCK = 64  # keys per iteration, four pages of 16


if triton is not None:

    @triton.jit
    def _decode_kernel(q, k, v, table, lengths, out, scale, stride_tb, stride_kh,
                       GROUP: tl.constexpr, PAD: tl.constexpr, HD: tl.constexpr, PAGE: tl.constexpr,
                       BLOCK: tl.constexpr):
        row, head = tl.program_id(0), tl.program_id(1)  # a request, and one of its KV heads
        length = tl.load(lengths + row)
        g, d = tl.arange(0, PAD), tl.arange(0, HD)  # the query heads of this group (padded for tl.dot)
        heads = head * GROUP + g
        query = tl.load(q + (row * tl.num_programs(1) * GROUP + heads)[:, None] * HD + d[None, :],
                        mask=(g < GROUP)[:, None], other=0.0)
        top = tl.full([PAD], float("-inf"), tl.float32)  # running max, normalizer and weighted sum
        norm = tl.zeros([PAD], tl.float32)
        acc = tl.zeros([PAD, HD], tl.float32)
        for start in range(0, length, BLOCK):
            n = start + tl.arange(0, BLOCK)
            valid = n < length
            page = tl.load(table + row * stride_tb + n // PAGE, mask=valid, other=0)
            at = head * stride_kh + (page * PAGE + n % PAGE)[:, None] * HD + d[None, :]
            keys = tl.load(k + at, mask=valid[:, None], other=0.0)
            score = tl.dot(query, tl.trans(keys)) * scale  # (PAD, BLOCK)
            score = tl.where(valid[None, :], score, float("-inf"))
            new_top = tl.maximum(top, tl.max(score, 1))
            weight = tl.exp(score - new_top[:, None])
            shrink = tl.exp(top - new_top)
            norm = norm * shrink + tl.sum(weight, 1)
            values = tl.load(v + at, mask=valid[:, None], other=0.0)
            acc = acc * shrink[:, None] + tl.dot(weight.to(values.dtype), values)
            top = new_top
        acc = acc / norm[:, None]
        tl.store(out + (row * tl.num_programs(1) * GROUP + heads)[:, None] * HD + d[None, :],
                 acc.to(out.dtype.element_ty), mask=(g < GROUP)[:, None])


def available(device: torch.device | str) -> bool:
    return triton is not None and torch.device(device).type == "cuda"


def decode_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, table: torch.Tensor,
                     lengths: torch.Tensor, page_size: int) -> torch.Tensor:
    """q: (rows, heads, head_dim), one query per row. k, v: (kv_heads, slots, head_dim), the pages of
    one layer. table: (rows, pages) int32 page numbers; lengths: (rows,) int32, the keys each row sees.
    Returns (rows, heads, head_dim)."""
    rows, heads, dim = q.shape
    kv_heads = k.shape[0]
    out = torch.empty_like(q)
    _decode_kernel[(rows, kv_heads)](
        q, k, v, table, lengths, out, dim ** -0.5, table.stride(0), k.stride(0),
        GROUP=heads // kv_heads, PAD=16, HD=dim, PAGE=page_size, BLOCK=BLOCK)
    return out

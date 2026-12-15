"""The model's small operations, each fused into one GPU kernel (Triton), with a plain PyTorch form for
machines without a GPU.

A step of an eager model spends its time on the CPU launching kernels one by one. A norm written in
PyTorch is eight launches, a rotary embedding six, and a layer has four norms and two rotations. Here
each of these is one launch, and attention reads the KV cache pages where they lie, for a prompt piece
and for a single new token alike, with no padding and no copy of the cache.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

BLOCK = 64  # keys an attention program reads at a time, four pages of 16
QUERIES = 16  # most tokens of one request that share an attention program


def gpu(x: torch.Tensor) -> bool:
    return triton is not None and x.is_cuda


if triton is not None:

    @triton.jit
    def _add_norm(x, r, w, out, eps, H: tl.constexpr, PAD: tl.constexpr, ADD: tl.constexpr):
        at = tl.program_id(0) * H + tl.arange(0, PAD)
        mask = tl.arange(0, PAD) < H
        value = tl.load(x + at, mask=mask, other=0.0).to(tl.float32)
        if ADD:
            value += tl.load(r + at, mask=mask, other=0.0).to(tl.float32)
            tl.store(x + at, value.to(x.dtype.element_ty), mask=mask)
            value = value.to(x.dtype.element_ty).to(tl.float32)  # normalize what was stored
        value *= tl.rsqrt(tl.sum(value * value, 0) / H + eps)
        weight = tl.load(w + tl.arange(0, PAD), mask=mask, other=0.0).to(tl.float32)
        tl.store(out + at, (value * weight).to(out.dtype.element_ty), mask=mask)

    @triton.jit
    def _prepare(qkv, qw, kw, cos, sin, positions, write, q, kc, vc, stride_kh, eps,
                 Q: tl.constexpr, KV: tl.constexpr, D: tl.constexpr, HALF: tl.constexpr):
        token, head = tl.program_id(0), tl.program_id(1)  # one head of q, k or v of one token
        i = tl.arange(0, HALF)
        base = qkv + (token * (Q + 2 * KV) + head) * D
        a = tl.load(base + i).to(tl.float32)
        b = tl.load(base + HALF + i).to(tl.float32)
        if head >= Q + KV:  # a value: into the cache as it is
            at = vc + (head - Q - KV) * stride_kh + tl.load(write + token) * D
            tl.store(at + i, a.to(vc.dtype.element_ty))
            tl.store(at + HALF + i, b.to(vc.dtype.element_ty))
        else:  # a query or a key: per-head RMS norm, then rotate by its position
            is_query = head < Q
            weight = qw if is_query else kw
            scale = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / D + eps)
            a *= scale * tl.load(weight + i).to(tl.float32)
            b *= scale * tl.load(weight + HALF + i).to(tl.float32)
            row = tl.load(positions + token) * D
            x = a * tl.load(cos + row + i) - b * tl.load(sin + row + i)
            y = b * tl.load(cos + row + HALF + i) + a * tl.load(sin + row + HALF + i)
            if is_query:
                at = q + (token * Q + head) * D
            else:
                at = kc + (head - Q) * stride_kh + tl.load(write + token) * D
            tl.store(at + i, x.to(q.dtype.element_ty))
            tl.store(at + HALF + i, y.to(q.dtype.element_ty))

    @triton.jit
    def _attend(q, k, v, table, blocks, out, norms, tops, scale, stride_tb, stride_kh, Q: tl.constexpr,
                GROUP: tl.constexpr, PAD: tl.constexpr, HD: tl.constexpr, PAGE: tl.constexpr,
                BLOCK: tl.constexpr, HEADS: tl.constexpr, SPLITS: tl.constexpr):
        block, head = tl.program_id(0), tl.program_id(1)  # up to Q tokens of a request, one KV head
        split = tl.program_id(2)  # and one part of its keys
        row = tl.load(blocks + block * 4)
        first = tl.load(blocks + block * 4 + 1)  # where the block's tokens are in the step
        count = tl.load(blocks + block * 4 + 2)
        position = tl.load(blocks + block * 4 + 3)  # of its first token
        g, d = tl.arange(0, PAD), tl.arange(0, HD)  # PAD query rows: GROUP heads of each of Q tokens
        token, sub = g // GROUP, g % GROUP
        real = (g < Q * GROUP) & (token < count)
        at_q = ((first + token) * HEADS + head * GROUP + sub)[:, None] * HD + d[None, :]
        query = tl.load(q + at_q, mask=real[:, None], other=0.0)
        top = tl.full([PAD], float("-inf"), tl.float32)  # running max, normalizer and weighted sum
        norm = tl.zeros([PAD], tl.float32)
        acc = tl.zeros([PAD, HD], tl.float32)
        length = position + count
        each = ((length + BLOCK - 1) // BLOCK + SPLITS - 1) // SPLITS * BLOCK  # keys a part holds
        for start in range(split * each, tl.minimum((split + 1) * each, length), BLOCK):
            n = start + tl.arange(0, BLOCK)
            valid = n < length
            page = tl.load(table + row * stride_tb + n // PAGE, mask=valid, other=0)
            at = head * stride_kh + (page * PAGE + n % PAGE)[:, None] * HD + d[None, :]
            keys = tl.load(k + at, mask=valid[:, None], other=0.0)
            score = tl.dot(query, tl.trans(keys)) * scale  # (PAD, BLOCK)
            seen = valid[None, :] & (n[None, :] <= (position + token)[:, None])  # causal
            score = tl.where(seen, score, float("-inf"))
            new_top = tl.maximum(top, tl.max(score, 1))
            weight = tl.where(seen, tl.exp(score - new_top[:, None]), 0.0)
            shrink = tl.where(new_top == float("-inf"), 1.0, tl.exp(top - new_top))
            norm = norm * shrink + tl.sum(weight, 1)
            values = tl.load(v + at, mask=valid[:, None], other=0.0)
            acc = acc * shrink[:, None] + tl.dot(weight.to(values.dtype), values)
            top = new_top
        if SPLITS == 1:
            tl.store(out + at_q, (acc / norm[:, None]).to(out.dtype.element_ty), mask=real[:, None])
        else:  # a part of the answer: its sums are left in float32 for _merge
            at = ((block * (HEADS // GROUP) + head) * SPLITS + split) * PAD + g
            tl.store(out + at[:, None] * HD + d[None, :], acc)
            tl.store(norms + at, norm)
            tl.store(tops + at, top)

    @triton.jit
    def _merge(accs, norms, tops, blocks, out, Q: tl.constexpr, GROUP: tl.constexpr, PAD: tl.constexpr,
               HD: tl.constexpr, HEADS: tl.constexpr, SPLITS: tl.constexpr):
        block, head = tl.program_id(0), tl.program_id(1)
        first = tl.load(blocks + block * 4 + 1)
        count = tl.load(blocks + block * 4 + 2)
        g, d = tl.arange(0, PAD), tl.arange(0, HD)
        token, sub = g // GROUP, g % GROUP
        real = (g < Q * GROUP) & (token < count)
        top = tl.full([PAD], float("-inf"), tl.float32)
        norm = tl.zeros([PAD], tl.float32)
        acc = tl.zeros([PAD, HD], tl.float32)
        for split in range(SPLITS):
            at = ((block * (HEADS // GROUP) + head) * SPLITS + split) * PAD + g
            other = tl.load(tops + at)  # -inf for a part that holds no key the token sees
            new_top = tl.maximum(top, other)
            mine = tl.where(top == float("-inf"), 0.0, tl.exp(top - new_top))
            theirs = tl.where(other == float("-inf"), 0.0, tl.exp(other - new_top))
            norm = norm * mine + tl.load(norms + at) * theirs
            acc = acc * mine[:, None] + tl.load(accs + at[:, None] * HD + d[None, :]) * theirs[:, None]
            top = new_top
        acc = acc / norm[:, None]
        at_q = ((first + token) * HEADS + head * GROUP + sub)[:, None] * HD + d[None, :]
        tl.store(out + at_q, acc.to(out.dtype.element_ty), mask=real[:, None])

    @triton.jit
    def _silu_mul(x, out, I: tl.constexpr, PART: tl.constexpr):
        row, part = tl.program_id(0), tl.program_id(1)
        i = part * PART + tl.arange(0, PART)
        mask = i < I
        gate = tl.load(x + row * 2 * I + i, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(x + row * 2 * I + I + i, mask=mask, other=0.0).to(tl.float32)
        tl.store(out + row * I + i, (gate * tl.sigmoid(gate) * up).to(out.dtype.element_ty), mask=mask)


def add_norm(x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Add `residual` to x in place, and return the RMS norm of x. x: (tokens, hidden)."""
    if gpu(x):
        out, width = torch.empty_like(x), x.shape[1]
        _add_norm[(x.shape[0],)](x, x if residual is None else residual, weight, out, eps,
                                 H=width, PAD=triton.next_power_of_2(width), ADD=residual is not None)
        return out
    if residual is not None:
        x += residual
    return rms_norm(x, weight, eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Root-mean-square norm over the last dimension, computed in float32."""
    value = x.float()
    return weight * (value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def prepare(qkv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, cos: torch.Tensor,
            sin: torch.Tensor, positions: torch.Tensor, write: torch.Tensor, k_cache: torch.Tensor,
            v_cache: torch.Tensor, heads: int, eps: float) -> torch.Tensor:
    """qkv: (tokens, heads + 2 * kv_heads, head_dim), the fused projection's output. Norm and rotate the
    queries and keys, store keys and values in their cache slots, and return the queries."""
    kv_heads, dim = k_cache.shape[0], k_cache.shape[2]
    if gpu(qkv):
        q = torch.empty((len(qkv), heads, dim), dtype=qkv.dtype, device=qkv.device)
        _prepare[(len(qkv), heads + 2 * kv_heads)](
            qkv, q_weight, k_weight, cos, sin, positions, write, q, k_cache, v_cache, k_cache.stride(0), eps,
            Q=heads, KV=kv_heads, D=dim, HALF=dim // 2)
        return q
    q, k, v = qkv.split([heads, kv_heads, kv_heads], dim=1)
    q = rotate(rms_norm(q, q_weight, eps), cos[positions][:, None], sin[positions][:, None])
    k = rotate(rms_norm(k, k_weight, eps), cos[positions][:, None], sin[positions][:, None])
    k_cache[:, write] = k.transpose(0, 1)
    v_cache[:, write] = v.transpose(0, 1)
    return q


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The rotary embedding: element i pairs with element i + head_dim / 2."""
    x1, x2 = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-x2, x1], dim=-1) * sin


def splits_for(requests: int) -> int:
    """The parts a request's keys are read in. A program reads its keys one tile after another, and a step
    with few requests has few programs, so its time grows with the context while the GPU sits mostly idle.
    With more requests there are programs enough, and merging parts only adds work."""
    return 8 if requests <= 2 else 4 if requests <= 4 else 1


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, table: torch.Tensor,
           blocks: list[tuple[torch.Tensor, int]], page_size: int) -> torch.Tensor:
    """q: (tokens, heads, head_dim). k, v: (kv_heads, slots, head_dim), the pages of one layer. table:
    (rows, pages) int32 page numbers. blocks: groups of (n, 4) int32 of row, first token, token count and
    first position, each with the most tokens a block of the group holds. A token attends to the cached
    keys of its row up to its own position. Returns (tokens, heads, head_dim)."""
    tokens, heads, dim = q.shape
    kv_heads = k.shape[0]
    group = heads // kv_heads
    out = torch.empty_like(q)
    for block, most in blocks:
        if gpu(q):
            pad, splits = max(16, triton.next_power_of_2(most * group)), splits_for(len(block))
            sums, norms, tops = out, out, out  # one part writes the answer itself
            if splits > 1:
                parts = len(block) * kv_heads * splits
                sums = q.new_empty((parts, pad, dim), dtype=torch.float32)
                norms, tops = (q.new_empty((parts, pad), dtype=torch.float32) for _ in range(2))
            _attend[(len(block), kv_heads, splits)](
                q, k, v, table, block, sums, norms, tops, dim ** -0.5, table.stride(0), k.stride(0), Q=most,
                GROUP=group, PAD=pad, HD=dim, PAGE=page_size, BLOCK=BLOCK, HEADS=heads, SPLITS=splits)
            if splits > 1:
                _merge[(len(block), kv_heads)](sums, norms, tops, block, out, Q=most, GROUP=group, PAD=pad,
                                               HD=dim, HEADS=heads, SPLITS=splits)
            continue
        for row, first, count, position in block.tolist():
            length = position + count
            slots = (table[row, :-(-length // page_size)].long()[:, None] * page_size
                     + torch.arange(page_size)).flatten()[:length]
            mask = torch.arange(length) <= position + torch.arange(count)[:, None]
            x = F.scaled_dot_product_attention(q[first:first + count].transpose(0, 1)[None], k[:, slots][None],
                                               v[:, slots][None], attn_mask=mask, enable_gqa=True)
            out[first:first + count] = x[0].transpose(0, 1)
    return out


def silu_mul(x: torch.Tensor) -> torch.Tensor:
    """x: (tokens, 2 * intermediate), gate then up. Returns silu(gate) * up."""
    if gpu(x):
        tokens, width = x.shape[0], x.shape[1] // 2
        part = min(1024, triton.next_power_of_2(width))
        out = x.new_empty((tokens, width))
        _silu_mul[(tokens, -(-width // part))](x, out, I=width, PART=part)
        return out
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up

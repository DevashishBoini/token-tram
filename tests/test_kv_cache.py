"""Paged cached decoding must match the full forward. Tiny random model on CPU."""

import pytest
import torch

from impl import kernels
from impl.config import ModelConfig
from impl.kv_cache import Paged, PagedKVCache
from impl.models.qwen3 import Qwen3ForCausalLM

CFG = ModelConfig(architecture="Qwen3ForCausalLM", vocab_size=50, hidden_size=32, intermediate_size=64,
                  num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, max_position_embeddings=64,
                  rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(CFG).eval()


@torch.no_grad()
def test_a_batch_in_scattered_pages_decodes_like_each_request_alone(model):
    generator = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, CFG.vocab_size, (n,), generator=generator) for n in (3, 7, 35)]
    cache = model.new_cache(32, 4)
    pages = [[] for _ in prompts]
    cached = [0, 0, 0]
    counts = [len(p) for p in prompts]

    def grant():  # one page at a time to each row in turn, so each row's pages are scattered
        for _ in range(9):
            for row in range(3):
                if len(pages[row]) * 4 < cached[row] + counts[row]:
                    pages[row].append(cache.take(1)[0])

    grant()
    last = torch.tensor(counts).cumsum(0) - 1
    logits = model(torch.cat(prompts), cache=Paged(cache, pages, cached, counts, "cpu"), last=last)[:, 0]
    cached = list(counts)
    for step in range(6):
        for row, p in enumerate(prompts):
            torch.testing.assert_close(logits[row], model(p[None])[0, -1], atol=1e-5, rtol=1e-5)
        new = logits.argmax(-1)
        prompts = [torch.cat([p, new[row:row + 1]]) for row, p in enumerate(prompts)]
        counts = [1, 1, 1]
        grant()
        logits = model(new, cache=Paged(cache, pages, cached, counts, "cpu"), last=torch.arange(3))[:, 0]
        cached = [c + 1 for c in cached]


@torch.no_grad()
def test_a_prompt_prefilled_in_pieces_matches_the_whole_prompt(model):
    generator = torch.Generator().manual_seed(4)
    prompt = torch.randint(0, CFG.vocab_size, (11,), generator=generator)
    whole = model(prompt[None])[0, -1]
    cache = model.new_cache(8, 4)
    pages = cache.take(3)
    for start, end in [(0, 4), (4, 9), (9, 11)]:
        logits = model(prompt[start:end], cache=Paged(cache, [pages], [start], [end - start], "cpu"),
                       last=torch.tensor([end - start - 1]))[0, 0]
    torch.testing.assert_close(logits, whole, atol=1e-5, rtol=1e-5)


def test_pages_are_taken_and_given_back_and_an_empty_pool_is_refused(model):
    cache = model.new_cache(5, 4)  # page 0 is the scratch page, so four can be taken
    assert cache.free_count() == 4
    pages = cache.take(3)
    assert 0 not in pages and len(set(pages)) == 3
    with pytest.raises(ValueError, match="full"):
        cache.take(2)
    cache.give(pages)
    assert cache.free_count() == 4


def test_a_row_without_enough_pages_is_refused(model):
    cache = model.new_cache(4, 4)
    with pytest.raises(ValueError, match="too few"):
        Paged(cache, [cache.take(1)], [3], [2], "cpu")


def test_cache_size_counts_only_kv_heads(model):
    assert model.new_cache(3, 10).nbytes() == 2 * CFG.num_layers * CFG.num_kv_heads * 30 * CFG.head_dim * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
@torch.no_grad()
def test_the_attention_kernel_matches_the_plain_form_on_a_mixed_batch():
    torch.manual_seed(3)
    heads, kv_heads, dim = 16, 8, 128  # as Qwen3-0.6B, which the kernel's tiles are sized for
    cache = PagedKVCache(1, kv_heads, dim, 80, 16, "cuda", torch.bfloat16)
    for t in cache.k + cache.v:
        t.copy_(torch.randn_like(t))
    cached, counts = [0, 17, 33, 100, 255], [40, 1, 16, 1, 17]  # prompt pieces and decode tokens
    pages = [cache.take(-(-(c + n) // 16)) for c, n in zip(cached, counts)]
    view = Paged(cache, pages, cached, counts, "cuda")
    q = torch.randn(sum(counts), heads, dim, device="cuda", dtype=torch.bfloat16)
    fast = kernels.attend(q, cache.k[0], cache.v[0], view.table, view.blocks, 16)
    slow = kernels.attend(q.cpu().float(), cache.k[0].cpu().float(), cache.v[0].cpu().float(), view.table.cpu(),
                          [(blocks.cpu(), most) for blocks, most in view.blocks], 16)
    torch.testing.assert_close(fast.cpu().float(), slow, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
@pytest.mark.parametrize("requests", [1, 3, 5])  # keys read in 8 parts, in 4, and in one
@torch.no_grad()
def test_the_attention_kernel_matches_the_plain_form_however_the_keys_are_split(requests):
    torch.manual_seed(4)
    heads, kv_heads, dim = 16, 8, 128
    cache = PagedKVCache(1, kv_heads, dim, 1000, 16, "cuda", torch.bfloat16)
    for t in cache.k + cache.v:
        t.copy_(torch.randn_like(t))
    for counts in ([1], [21]):  # decode tokens, and prompt pieces that start in one part and end in another
        counts = counts * requests
        cached = [2000, 3, 130, 700, 64][:requests]
        pages = [cache.take(-(-(c + n) // 16)) for c, n in zip(cached, counts)]
        view = Paged(cache, pages, cached, counts, "cuda")
        q = torch.randn(sum(counts), heads, dim, device="cuda", dtype=torch.bfloat16)
        fast = kernels.attend(q, cache.k[0], cache.v[0], view.table, view.blocks, 16)
        slow = kernels.attend(q.cpu().float(), cache.k[0].cpu().float(), cache.v[0].cpu().float(),
                              view.table.cpu(), [(blocks.cpu(), most) for blocks, most in view.blocks], 16)
        torch.testing.assert_close(fast.cpu().float(), slow, atol=3e-2, rtol=3e-2)
        cache.give([p for row in pages for p in row])

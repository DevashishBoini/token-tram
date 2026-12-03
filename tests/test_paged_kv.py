"""Paged KV cache: same results as the contiguous cache, and the pool's page accounting.
Tiny random float32 model, no weights, so it runs on CPU."""

import pytest
import torch

from impl.config import ModelConfig
from impl.models.qwen3 import Qwen3ForCausalLM
from impl.paged_kv import PagePool, PoolExhausted
from impl.pipeline.messages import Request
from impl.scheduler import Job, Scheduler
import threading

CFG = ModelConfig(
    architecture="Qwen3ForCausalLM",
    vocab_size=50,
    hidden_size=32,
    intermediate_size=64,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,
    head_dim=8,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    tie_word_embeddings=True,
)


def make_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(CFG).eval()


def make_pool(num_pages: int, page_size: int = 4) -> PagePool:
    return PagePool(CFG.num_layers, CFG.num_kv_heads, CFG.head_dim, num_pages, page_size,
                    device="cpu", dtype=torch.float32)


@torch.no_grad()
def test_paged_decode_matches_contiguous_cache():
    """Prefill and then decode several tokens, across page boundaries: the logits must match the
    contiguous cache at every step."""
    model = make_model()
    prompt = torch.randint(0, CFG.vocab_size, (1, 6))  # spans two 4-position pages
    tokens = torch.tensor([3, 17, 8, 41, 2])

    contiguous = model.new_cache(6 + len(tokens))
    paged = make_pool(num_pages=8).new_cache()
    a = model(prompt, logits_to_keep=1, cache=contiguous)
    b = model(prompt, logits_to_keep=1, cache=paged)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    for t in tokens:
        a = model(t.view(1, 1), logits_to_keep=1, cache=contiguous)
        b = model(t.view(1, 1), logits_to_keep=1, cache=paged)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    assert paged.length == 6 + len(tokens)


@torch.no_grad()
def test_paged_chunked_prefill_and_batched_decode_match():
    """A prompt split into chunks, packed with another request, then decoded in one batch, must
    match the contiguous cache with the whole prompts prefilled at once."""
    model = make_model()
    prompts = [torch.randint(0, CFG.vocab_size, (n,)) for n in (5, 3)]
    pool = make_pool(num_pages=16)
    paged = [pool.new_cache(), pool.new_cache()]
    model.prefill_batch([prompts[0][:2], prompts[1]], paged, [False, True])  # chunk 1 + the other request
    model.prefill_batch([prompts[0][2:]], [paged[0]])                       # chunk 2 of the first request

    reference = [model.new_cache(12), model.new_cache(12)]
    model.prefill_batch(prompts, reference)

    nxt = torch.tensor([9, 21])
    torch.testing.assert_close(model.decode_batch(nxt, paged), model.decode_batch(nxt, reference),
                               atol=1e-5, rtol=1e-5)


def test_pool_allocates_and_frees_pages():
    pool = make_pool(num_pages=4)
    cache = pool.new_cache()
    model = make_model()
    with torch.no_grad():
        model(torch.randint(0, CFG.vocab_size, (1, 6)), cache=cache)  # 6 positions = 2 pages of 4
    assert len(cache.pages) == 2 and pool.used_pages == 2 and pool.free_pages == 2
    cache.free()
    assert pool.used_pages == 0 and pool.free_pages == 4 and cache.length == 0


def test_pool_exhaustion_is_reported():
    pool = make_pool(num_pages=1)
    cache = pool.new_cache()
    with pytest.raises(PoolExhausted):
        with torch.no_grad():
            make_model()(torch.randint(0, CFG.vocab_size, (1, 5)), cache=cache)  # needs 2 pages, 1 exists


def test_reservations_round_up_to_whole_pages():
    s = Scheduler(max_batch=8, kv_budget_tokens=64, max_queue=10, page_size=16)
    req = Request(uid="a", input_ids=[1] * 20, max_new_tokens=10, sampling={}, ignore_eos=True, text_mode=False)
    job = Job(request=req, enqueued_at=0.0, credits=4, cancel_event=threading.Event())
    assert s.tokens_needed(job) == 32  # 30 positions -> two pages of 16


def check_batched_paged_decode(before_pool=lambda: None):
    """Several requests of different lengths decoded together on pages: same logits as each one
    decoded alone on a contiguous cache. before_pool runs after the model is built, before the pool."""
    model = make_model()
    prompts = [torch.randint(0, CFG.vocab_size, (n,)) for n in (3, 7, 5)]
    before_pool()
    pool = make_pool(num_pages=32)
    paged = [pool.new_cache() for _ in prompts]
    model.prefill_batch(prompts, paged)
    nxt = torch.tensor([4, 19, 30])
    batched = model.decode_paged(nxt, paged)  # (3, vocab)

    for i, prompt in enumerate(prompts):
        alone = model.new_cache(len(prompt) + 1)
        model(prompt[None], logits_to_keep=1, cache=alone)
        single = model(nxt[i].view(1, 1), logits_to_keep=1, cache=alone)[0, -1]
        torch.testing.assert_close(batched[i], single, atol=1e-5, rtol=1e-5)
    assert [c.length for c in paged] == [len(p) + 1 for p in prompts]


@torch.no_grad()
def test_paged_batched_decode_matches_contiguous_per_row():
    check_batched_paged_decode()


@torch.no_grad()
def test_recomputing_after_preemption_gives_the_same_logits():
    """A request preempted after some output is recomputed from prompt + output[:-1]; its next
    logits must equal those of the uninterrupted request."""
    model = make_model()
    prompt = torch.randint(0, CFG.vocab_size, (1, 6))
    steps = torch.tensor([7, 12, 3])  # tokens fed one by one, as decode would feed them

    pool = make_pool(num_pages=16)
    running = pool.new_cache()
    model(prompt, logits_to_keep=1, cache=running)
    for t in steps:
        model(t.view(1, 1), logits_to_keep=1, cache=running)
    uninterrupted = model(torch.tensor([[9]]), logits_to_keep=1, cache=running)[0, -1]

    # preempted: the cache is gone; recompute everything the cache held, then feed the same token
    running.free()
    recomputed = pool.new_cache()
    replay = torch.cat([prompt[0], steps])  # prompt + output so far (all of it is in the cache)
    model(replay[None], logits_to_keep=1, cache=recomputed)
    resumed = model(torch.tensor([[9]]), logits_to_keep=1, cache=recomputed)[0, -1]
    torch.testing.assert_close(resumed, uninterrupted, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_paged_decode_single_request_matches_contiguous():
    """Diagnostic: the same check as the batched test, for one request. If this passes and the batched
    test fails, the difference comes from batching (padding, mask or per-row slots), not the layout."""
    model = make_model()
    prompt = torch.randint(0, CFG.vocab_size, (1, 5))
    pool = make_pool(num_pages=8)
    paged = pool.new_cache()
    model(prompt, logits_to_keep=1, cache=paged)
    alone = model.new_cache(6)
    model(prompt, logits_to_keep=1, cache=alone)
    nxt = torch.tensor([4])
    torch.testing.assert_close(model.decode_paged(nxt, [paged])[0],
                               model(nxt.view(1, 1), logits_to_keep=1, cache=alone)[0, -1],
                               atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_adopted_prefix_gives_the_same_logits_as_a_full_prefill():
    """A request that starts from another request's full pages, and prefills only the rest of its
    prompt, must get the logits of prefilling the whole prompt itself."""
    model = make_model()
    prompt = torch.randint(0, CFG.vocab_size, (1, 11))  # two full pages of 4, then 3 more
    pool = make_pool(num_pages=16)

    owner = pool.new_cache()
    model(prompt[:, :8], logits_to_keep=1, cache=owner)  # computes the shared prefix
    reader = pool.new_cache()
    reader.adopt(owner.pages[:2])
    assert reader.length == 8 and reader.shared == 2
    resumed = model(prompt[:, 8:], logits_to_keep=1, cache=reader)

    full = model(prompt, logits_to_keep=1, cache=make_pool(num_pages=16).new_cache())
    torch.testing.assert_close(resumed, full, atol=1e-5, rtol=1e-5)
    assert len(reader.pages) == 3 and reader.pages[:2] == owner.pages[:2]


def test_free_returns_only_the_pages_the_cache_owns():
    pool = make_pool(num_pages=8)
    owner = pool.new_cache()
    with torch.no_grad():
        make_model()(torch.randint(0, CFG.vocab_size, (1, 8)), cache=owner)  # two pages
    reader = pool.new_cache()
    reader.adopt(owner.pages)
    reader.ensure(12)  # one page of its own
    assert pool.used_pages == 3
    reader.free()
    assert pool.used_pages == 2  # the shared pages stay where they were


def test_share_swaps_in_the_trees_pages_and_frees_the_duplicates():
    pool = make_pool(num_pages=8)
    cache = pool.new_cache()
    cache.ensure(8)  # two own pages
    mine = list(cache.pages)
    tree_page = pool.alloc(1)[0]  # a page the tree holds for the same first four tokens
    cache.share([tree_page, mine[1]], unused=[mine[0]])
    assert cache.pages == [tree_page, mine[1]] and cache.shared == 2
    assert pool.free_pages == 8 - 3 + 1  # the duplicate went back; the tree's page and the other two stay out
    assert cache.slot_ids[:4].tolist() == [tree_page * 4 + i for i in range(4)]


@torch.no_grad()
def test_batched_decode_does_not_depend_on_what_memory_held_before(monkeypatch):
    """Padding and the unwritten tail of a page are masked in attention, but a masked NaN still poisons
    the result (0 x NaN). Memory handed out by torch.empty is NaN here, as leftover GPU memory can be;
    the pool must not rely on it."""
    real_empty = torch.empty

    def poisoned_empty(*size, dtype=None, **kwargs):
        out = real_empty(*size, dtype=dtype, **kwargs)
        return out.fill_(float("nan")) if out.is_floating_point() else out

    check_batched_paged_decode(lambda: monkeypatch.setattr(torch, "empty", poisoned_empty))

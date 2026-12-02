"""Optimistic admission, preemption and replay in the scheduler. Real page pool on CPU, no model."""

import threading

import torch

from impl.paged_kv import PagePool
from impl.pipeline.messages import Request
from impl.scheduler import Job, Scheduler


def job(uid, prompt_len, max_new):
    req = Request(uid=uid, input_ids=list(range(1, prompt_len + 1)), max_new_tokens=max_new,
                  sampling={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": 0},
                  ignore_eos=True, text_mode=False)
    return Job(request=req, enqueued_at=0.0, credits=8, cancel_event=threading.Event())


def pool_of(num_pages, page_size=4):
    return PagePool(num_layers=1, num_kv_heads=1, head_dim=2, num_pages=num_pages, page_size=page_size,
                    device="cpu", dtype=torch.float32)


def scheduler(pool, max_batch=8):
    return Scheduler(max_batch=max_batch, kv_budget_tokens=pool.num_pages * pool.page_size, max_queue=10,
                     page_size=pool.page_size, optimistic=True, free_pages=lambda: pool.free_pages)


def test_optimistic_admission_checks_pages_for_the_prompt_with_headroom():
    pool = pool_of(num_pages=4)
    s = scheduler(pool)
    s.submit(job("a", 8, 4))   # prompt of 8 needs 2 pages
    s.submit(job("b", 8, 4))
    assert s.admit_next().request.uid == "a"       # 2 pages + 0 running headroom <= 4 free
    assert s.admit_next().request.uid == "b"       # 2 pages + 1 running headroom <= 4 free
    for j in (s.running[0], s.running[1]):         # prefill allocates their pages: the pool is full
        j.cache = pool.new_cache()
        j.cache.ensure(8)
    s.submit(job("c", 4, 4))
    assert s.admit_next() is None                  # 1 page + 2 headroom > 0 free; waits


def test_preempt_frees_pages_keeps_output_and_requeues_at_the_front():
    pool = pool_of(num_pages=8)
    s = scheduler(pool)
    a = job("a", 6, 10)
    s.submit(a)
    s.admit_next()
    a.cache = pool.new_cache()
    a.cache.ensure(6)
    a.cache.advance(6)
    a.prefilled = 6
    a.generated = [40, 41, 42]          # three tokens read; the cache holds the prompt and the first two
    a.count = 3
    a.last = 42
    s.submit(job("b", 4, 10))
    s.preempt(a)
    assert pool.used_pages == 0 and a.cache is None
    assert s.waiting[0] is a                       # back at the front of the queue
    assert a.replay == [1, 2, 3, 4, 5, 6, 40, 41]  # prompt + output so far, minus the last token
    assert a.prefilled == 0 and a.target_len == 8 and not a.decoding
    assert a.preemptions == 1 and a.count == 3 and a.last == 42


def test_replay_completes_the_sequence_and_then_the_request_decodes():
    pool = pool_of(num_pages=8)
    s = scheduler(pool)
    a = job("a", 4, 10)
    s.submit(a)
    s.admit_next()
    a.generated = [9, 9]
    a.count = 2
    a.last = 9
    a.replay = [1, 2, 3, 4, 9]
    a.prefilled = 5
    assert a.decoding                               # the whole replayed sequence is in the cache


def test_unadmit_returns_a_new_request_to_the_front_without_touching_pages():
    pool = pool_of(num_pages=8)
    s = scheduler(pool)
    a, b = job("a", 4, 10), job("b", 4, 10)
    s.submit(a)
    s.submit(b)
    s.admit_next()
    s.admit_next()
    s.unadmit(b)
    assert s.waiting[0] is b and b not in s.running and pool.used_pages == 0


def test_victim_is_the_most_recently_admitted_request_that_holds_pages():
    pool = pool_of(num_pages=8)
    s = scheduler(pool)
    a, b = job("a", 4, 10), job("b", 4, 10)
    s.submit(a)
    s.submit(b)
    s.admit_next()
    s.admit_next()
    b.cache = pool.new_cache()
    b.cache.ensure(4)
    assert s.victim() is b


def test_reserve_admission_plans_without_pages_so_the_contiguous_cache_works():
    """Regression: planning a prefill step must not look for pages when admission reserves room, since
    the contiguous cache has no pages."""
    class ContiguousLike:  # stands in for KVCache: no `pages` attribute
        length = 0

    s = Scheduler(max_batch=4, kv_budget_tokens=100, max_queue=10)
    a = job("a", 6, 4)
    s.submit(a)
    a.cache = ContiguousLike()
    plan = s.next_prefill(10)
    assert [(j.request.uid, n) for j, n in plan] == [("a", 6)]

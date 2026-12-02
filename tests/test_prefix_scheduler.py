"""Prefix reuse in the scheduler: matching at admission, locks, publishing, and admission that counts
cached pages nobody holds as free. Real page pool on CPU, no model. Page size 4."""

import threading

import torch

from impl.paged_kv import PagePool
from impl.pipeline.messages import Request
from impl.radix_cache import RadixCache
from impl.scheduler import Job, Scheduler

PS = 4


def job(uid, tokens, max_new=4):
    req = Request(uid=uid, input_ids=list(tokens), max_new_tokens=max_new,
                  sampling={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": 0},
                  ignore_eos=True, text_mode=False)
    return Job(request=req, enqueued_at=0.0, credits=8, cancel_event=threading.Event())


def setup(num_pages, max_batch=8):
    pool = PagePool(num_layers=1, num_kv_heads=1, head_dim=2, num_pages=num_pages, page_size=PS,
                    device="cpu", dtype=torch.float32)
    tree = RadixCache(PS)
    sched = Scheduler(max_batch=max_batch, kv_budget_tokens=num_pages * PS, max_queue=10, page_size=PS,
                      optimistic=True, free_pages=lambda: pool.free_pages + tree.evictable_pages(),
                      prefix=tree)
    return pool, tree, sched


def run_prefill(pool, sched, j):
    """Admit j and pretend its whole prompt was prefilled, as the engine would."""
    sched.submit(j)
    assert sched.admit_next() is j
    j.cache = pool.new_cache()
    if j.shared:
        j.cache.adopt(j.shared)
    j.cache.ensure(j.prompt_len)
    j.cache.advance(j.prompt_len - j.cache.length)
    j.prefilled = j.prompt_len


def test_second_request_takes_the_cached_pages_and_prefills_the_rest():
    pool, tree, sched = setup(num_pages=8)
    a = job("a", range(1, 11))  # 10 tokens: two full pages and a partial one
    run_prefill(pool, sched, a)
    sched.publish(a)
    assert a.cache.shared == 2 and tree.cached_pages() == 2

    b = job("b", range(1, 13))  # the same first 8 tokens, then 4 more
    sched.submit(b)
    plan = sched.next_prefill(token_budget=100)
    assert plan == [(b, 4)]  # only the tokens after the cached pages
    assert b.shared == a.cache.pages[:2] and b.prefilled == 8
    assert sched.plan_pages(b, 4) == 1  # the shared pages cost nothing


def test_a_prompt_that_is_all_cached_still_prefills_its_last_page():
    pool, tree, sched = setup(num_pages=8)
    a = job("a", range(1, 9))  # exactly two pages
    run_prefill(pool, sched, a)
    sched.publish(a)
    b = job("b", range(1, 9))
    sched.submit(b)
    plan = sched.next_prefill(token_budget=100)
    assert b.prefilled == 4 and plan == [(b, 4)]  # one page is shared, the last tokens are computed


def test_cached_pages_nobody_holds_count_as_free_for_admission():
    pool, tree, sched = setup(num_pages=4)
    a = job("a", range(1, 13))  # 12 tokens = 3 pages
    run_prefill(pool, sched, a)
    sched.publish(a)
    sched.release(a)  # all 3 pages are full, so the tree keeps them
    assert pool.free_pages + tree.evictable_pages() == 4
    other = job("x", range(100, 112))  # unrelated, needs 3 pages: one is free, two only by eviction
    sched.submit(other)
    assert sched.admit_next() is other


def test_locked_pages_do_not_count_and_unlock_on_release_and_preempt():
    pool, tree, sched = setup(num_pages=8)
    a = job("a", range(1, 11))
    run_prefill(pool, sched, a)
    sched.publish(a)
    assert tree.evictable_pages() == 0  # a holds them
    sched.release(a)
    assert tree.evictable_pages() == 2

    b = job("b", range(1, 13))
    run_prefill(pool, sched, b)
    assert tree.evictable_pages() == 0  # b took them
    b.generated = [50]
    sched.preempt(b)
    assert tree.evictable_pages() == 2 and b.shared == [] and b.prefilled == 0


def test_unadmit_gives_the_lock_back():
    pool, tree, sched = setup(num_pages=8)
    a = job("a", range(1, 11))
    run_prefill(pool, sched, a)
    sched.publish(a)
    sched.release(a)
    b = job("b", range(1, 13))
    sched.submit(b)
    assert sched.admit_next() is b and tree.evictable_pages() == 0
    sched.unadmit(b)
    assert tree.evictable_pages() == 2 and b.prefilled == 0 and sched.waiting[0] is b


def test_publish_replaces_a_duplicate_page_with_the_trees():
    """Two requests with the same prompt prefilled before either published: the second one's pages
    for those tokens are duplicates and go back to the pool."""
    pool, tree, sched = setup(num_pages=8)
    a = job("a", range(1, 9))
    b = job("b", range(1, 9))
    sched.submit(a)
    sched.submit(b)
    assert sched.admit_next() is a and sched.admit_next() is b  # both miss: the tree is empty
    for j in (a, b):
        j.cache = pool.new_cache()
        j.cache.ensure(8)
        j.cache.advance(8)
        j.prefilled = 8
    used = pool.used_pages
    sched.publish(a)
    sched.publish(b)
    assert tree.cached_pages() == 2 and b.cache.pages == a.cache.pages  # one set of pages in the tree
    assert pool.used_pages == used - 2  # b's duplicates were freed

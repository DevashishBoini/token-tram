"""Continuous batching: batched decode must match one request at a time, and the scheduler's
admission and step rules. Tiny random float32 model and no weights, so it runs on CPU."""

import threading

import torch

from impl.config import ModelConfig
from impl.models.qwen3 import Qwen3ForCausalLM
from impl.pipeline.messages import Request
from impl.scheduler import Job, Scheduler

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


@torch.no_grad()
def test_decode_batch_matches_one_request_at_a_time():
    """Three requests with different prompt lengths, decoded together, must give the same
    logits as each one decoded alone."""
    model = make_model()
    prompts = [torch.randint(0, CFG.vocab_size, (1, n)) for n in (3, 7, 5)]
    next_tokens = torch.tensor([11, 22, 33])

    batch_caches = [model.new_cache(12) for _ in prompts]
    for prompt, cache in zip(prompts, batch_caches):
        model(prompt, logits_to_keep=1, cache=cache)  # prefill each request on its own
    batched = model.decode_batch(next_tokens, batch_caches)  # (3, vocab)

    for i, prompt in enumerate(prompts):
        alone = model.new_cache(12)
        model(prompt, logits_to_keep=1, cache=alone)
        single = model(next_tokens[i].view(1, 1), logits_to_keep=1, cache=alone)[0, -1]
        torch.testing.assert_close(batched[i], single, atol=1e-5, rtol=1e-5)

    assert [c.length for c in batch_caches] == [p.shape[1] + 1 for p in prompts]


@torch.no_grad()
def test_other_rows_do_not_change_a_requests_logits():
    """Request 0 gets the same logits whichever other request shares the batch."""
    model = make_model()
    prompt0 = torch.randint(0, CFG.vocab_size, (1, 4))
    other_a = torch.randint(0, CFG.vocab_size, (1, 6))
    other_b = torch.randint(0, CFG.vocab_size, (1, 3))

    def row0_logits(other_prompt):
        c0, c1 = model.new_cache(8), model.new_cache(8)
        model(prompt0, logits_to_keep=1, cache=c0)
        model(other_prompt, logits_to_keep=1, cache=c1)
        return model.decode_batch(torch.tensor([7, 9]), [c0, c1])[0]

    torch.testing.assert_close(row0_logits(other_a), row0_logits(other_b), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_packed_prefill_matches_one_request_at_a_time():
    """Several prompts prefilled in one packed pass give the same last-position logits as
    each prompt prefilled alone."""
    model = make_model()
    prompts = [torch.randint(0, CFG.vocab_size, (n,)) for n in (3, 7, 5)]
    caches = [model.new_cache(16) for _ in prompts]
    batched = model.prefill_batch(prompts, caches)  # (3, vocab)

    for i, prompt in enumerate(prompts):
        alone = model.new_cache(16)
        single = model(prompt[None], logits_to_keep=1, cache=alone)[0, -1]
        torch.testing.assert_close(batched[i], single, atol=1e-5, rtol=1e-5)
        assert caches[i].length == prompt.shape[0]


@torch.no_grad()
def test_prefill_skips_logits_for_intermediate_chunks():
    """need_logits=False leaves a chunk's logits out: only the completing request gets a row."""
    model = make_model()
    prompt = torch.randint(0, CFG.vocab_size, (9,))
    other = torch.randint(0, CFG.vocab_size, (4,))
    whole = model(prompt[None], logits_to_keep=1, cache=model.new_cache(12))[0, -1]

    chunked, other_cache = model.new_cache(12), model.new_cache(12)
    first = model.prefill_batch([prompt[:5], other], [chunked, other_cache], [False, True])
    assert first.shape == (1, CFG.vocab_size)  # only the second request needed logits
    last = model.prefill_batch([prompt[5:]], [chunked], [True])
    torch.testing.assert_close(last[0], whole, atol=1e-5, rtol=1e-5)
    assert model.prefill_batch([prompt[:3]], [model.new_cache(4)], [False]).shape == (0, CFG.vocab_size)


@torch.no_grad()
def test_chunked_prefill_matches_whole_prompt():
    """A prompt split into two chunks, the second packed with another request, gives the same
    logits and the same next decode step as the whole prompt at once."""
    model = make_model()
    prompt = torch.randint(0, CFG.vocab_size, (9,))
    other = torch.randint(0, CFG.vocab_size, (4,))

    whole = model.new_cache(12)
    expected = model(prompt[None], logits_to_keep=1, cache=whole)[0, -1]

    chunked = model.new_cache(12)
    other_cache = model.new_cache(12)
    model.prefill_batch([prompt[:5]], [chunked], [False])  # first chunk, alone
    logits = model.prefill_batch([prompt[5:], other], [chunked, other_cache])[0]  # second chunk, packed
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
    assert chunked.length == 9

    nxt = torch.tensor([3])
    torch.testing.assert_close(
        model.decode_batch(nxt, [chunked])[0], model.decode_batch(nxt, [whole])[0],
        atol=1e-5, rtol=1e-5)


# ----- scheduler (capacity is counted in token positions) -----

def job(uid: str, prompt_len: int, max_new: int, credits: int = 4) -> Job:
    req = Request(uid=uid, input_ids=[1] * prompt_len, max_new_tokens=max_new,
                  sampling={"temperature": 0.0, "top_k": 0, "top_p": 1.0, "seed": 0},
                  ignore_eos=True, text_mode=False)
    return Job(request=req, enqueued_at=0.0, credits=credits, cancel_event=threading.Event())


def test_admission_respects_max_batch():
    s = Scheduler(max_batch=2, kv_budget_tokens=10**9, max_queue=10)
    for uid in "abc":
        assert s.submit(job(uid, 2, 2)) == "queued"
    assert s.admit_next().request.uid == "a"
    assert s.admit_next().request.uid == "b"
    assert s.admit_next() is None  # batch full, c waits


def test_admission_respects_kv_budget_and_is_fifo():
    # each request reserves (prompt + max_new) positions; the budget is 25
    s = Scheduler(max_batch=8, kv_budget_tokens=25, max_queue=10)
    s.submit(job("a", 5, 5))  # 10
    s.submit(job("b", 5, 5))  # 10
    s.submit(job("c", 3, 3))  # 6: 20 + 6 = 26 does not fit
    s.submit(job("d", 1, 1))  # 2: would fit (22), but it is behind c, so it must wait
    assert s.admit_next().request.uid == "a"
    assert s.admit_next().request.uid == "b"
    assert s.admit_next() is None
    assert s.reserved_tokens == 20


def test_finished_request_frees_room_for_the_next():
    s = Scheduler(max_batch=8, kv_budget_tokens=20, max_queue=10)
    a, b = job("a", 5, 5), job("b", 5, 5)
    s.submit(a)
    s.submit(b)
    assert s.admit_next() is a
    assert s.admit_next() is b
    s.submit(job("c", 5, 5))
    assert s.admit_next() is None  # full
    s.release(a)
    assert s.admit_next().request.uid == "c"
    assert s.reserved_tokens == 20


def test_request_larger_than_budget_is_refused_at_submit():
    s = Scheduler(max_batch=8, kv_budget_tokens=10, max_queue=10)
    assert s.submit(job("big", 8, 8)) == "too_large"  # 16 positions never fit


def test_full_queue_is_reported():
    s = Scheduler(max_batch=1, kv_budget_tokens=10**9, max_queue=1)
    assert s.submit(job("a", 1, 1)) == "queued"
    assert s.submit(job("b", 1, 1)) == "full"


def test_prefill_plan_splits_long_prompts_and_continues_them_first():
    s = Scheduler(max_batch=8, kv_budget_tokens=10**9, max_queue=10)
    a, b = job("a", 6, 2), job("b", 6, 2)
    s.submit(a)
    s.submit(b)
    plan = s.next_prefill(10)
    assert [(j.request.uid, n) for j, n in plan] == [("a", 6), ("b", 4)]  # b is split at the budget
    a.prefilled += 6
    b.prefilled += 4
    assert a.decoding and not b.decoding  # a joins decode; b still has 2 prompt tokens to go

    s.submit(job("c", 3, 2))
    plan = s.next_prefill(10)
    assert [(j.request.uid, n) for j, n in plan] == [("b", 2), ("c", 3)]  # b finishes before c is admitted


def test_no_prefill_when_nothing_waits():
    s = Scheduler(max_batch=8, kv_budget_tokens=10**9, max_queue=10)
    assert s.next_prefill(10) == []


def test_schedule_matches_worked_example():
    """A and B arrive together, C after step 0. Two slots, prefill first, A asks for 2 tokens,
    B for 5, C for 2. The trace must match the worked example in the scheduling notes."""
    s = Scheduler(max_batch=2, kv_budget_tokens=10**9, max_queue=10)
    a, b, c = job("A", 1, 2), job("B", 1, 5), job("C", 1, 2)
    trace: list[tuple[str, list[str]]] = []

    def prefill(plan):
        names = [j.request.uid for j, _ in plan]
        for j, n in plan:
            j.prefilled += n
            if j.decoding:  # a completed prompt yields its first token
                j.count += 1
        trace.append(("prefill", names))

    def decode():
        ready = [j for j in s.running if j.decoding]
        trace.append(("decode", [j.request.uid for j in ready]))
        for j in ready:
            j.count += 1
            if j.count >= j.request.max_new_tokens:
                s.release(j)

    s.submit(a)
    s.submit(b)
    plan = s.next_prefill(100)
    prefill(plan)  # step 0
    s.submit(c)  # C arrives after step 0
    for _ in range(5):  # steps 1 to 5
        plan = s.next_prefill(100)
        prefill(plan) if plan else decode()

    assert trace == [
        ("prefill", ["A", "B"]),
        ("decode", ["A", "B"]),
        ("prefill", ["C"]),
        ("decode", ["B", "C"]),
        ("decode", ["B"]),
        ("decode", ["B"]),
    ]

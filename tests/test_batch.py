"""Continuous batching: batched decode must match one request at a time, and the scheduler's
admission and step rules. Tiny random float32 model and no weights, so it runs on CPU."""

import torch

from impl.config import ModelConfig
from impl.models.qwen3 import Qwen3ForCausalLM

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

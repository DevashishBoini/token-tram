"""KV cache: cached decoding must match the no-cache forward. Tiny random model, no weights."""

import pytest
import torch

from impl.config import ModelConfig
from impl.generate import generate
from impl.models.qwen3 import Qwen3ForCausalLM

CFG = ModelConfig(
    architecture="Qwen3ForCausalLM",
    vocab_size=50,
    hidden_size=32,
    intermediate_size=64,
    num_layers=2,
    num_heads=4,
    num_kv_heads=2,  # GQA: two query heads share each KV head
    head_dim=8,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    tie_word_embeddings=True,
)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(CFG).eval()


@torch.no_grad()
def test_cached_steps_match_full_forward(model):
    ids = torch.randint(0, CFG.vocab_size, (1, 12))
    cache = model.new_cache(12)
    # Prefill the first 5 tokens: the last logits predict the token at position 5.
    cached = {4: model(ids[:, :5], logits_to_keep=1, cache=cache)[:, -1]}
    for t in range(5, 12):  # then one new token per step
        cached[t] = model(ids[:, t : t + 1], logits_to_keep=1, cache=cache)[:, -1]
    assert cache.length == 12

    for t in range(4, 12):
        full = model(ids[:, : t + 1], logits_to_keep=1)[:, -1]  # no cache: whole prefix again
        torch.testing.assert_close(cached[t], full, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_chunked_prefill_matches_single_prefill(model):
    """A second chunk after the cache uses the offset mask (not is_causal)."""
    ids = torch.randint(0, CFG.vocab_size, (1, 10))
    whole = model(ids, cache=model.new_cache(10))

    cache = model.new_cache(10)
    first = model(ids[:, :4], cache=cache)
    second = model(ids[:, 4:], cache=cache)
    torch.testing.assert_close(torch.cat([first, second], dim=1), whole, atol=1e-5, rtol=1e-5)


@torch.no_grad()
@pytest.mark.parametrize("kwargs", [
    {},  # greedy
    {"temperature": 0.9, "top_k": 10, "top_p": 0.9, "seed": 3},  # sampled
])
def test_generate_same_tokens_with_and_without_cache(model, kwargs):
    prompt = torch.randint(0, CFG.vocab_size, (1, 6))
    with_cache = generate(model, prompt, 15, eos_token_ids=(), use_cache=True, **kwargs)
    without = generate(model, prompt, 15, eos_token_ids=(), use_cache=False, **kwargs)
    assert with_cache == without
    assert len(with_cache) == 15


def test_cache_capacity_is_enforced(model):
    cache = model.new_cache(4)
    with pytest.raises(ValueError, match="full"):
        model(torch.zeros(1, 5, dtype=torch.long), cache=cache)


def test_cache_longer_than_model_context_is_rejected(model):
    with pytest.raises(ValueError, match="exceeds"):
        model.new_cache(CFG.max_position_embeddings + 1)


def test_cache_size_counts_only_kv_heads(model):
    cache = model.new_cache(10)
    # keys and values, every layer, every stored KV head: GQA stores 2 heads, not 4.
    expected = 2 * CFG.num_layers * CFG.num_kv_heads * 10 * CFG.head_dim * 4  # float32 here
    assert cache.nbytes() == expected

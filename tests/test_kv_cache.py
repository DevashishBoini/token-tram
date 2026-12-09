"""Cached decoding must match the full forward. Tiny random model on CPU."""

import pytest
import torch

from impl.config import ModelConfig
from impl.models.qwen3 import Qwen3ForCausalLM

CFG = ModelConfig(architecture="Qwen3ForCausalLM", vocab_size=50, hidden_size=32, intermediate_size=64,
                  num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, max_position_embeddings=64,
                  rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(CFG).eval()


@torch.no_grad()
def test_cached_steps_match_the_full_forward(model):
    ids = torch.randint(0, CFG.vocab_size, (1, 12))
    cache = model.new_cache(12)
    cached = {4: model(ids[:, :5], logits_to_keep=1, cache=cache)[:, -1]}
    for t in range(5, 12):
        cached[t] = model(ids[:, t:t + 1], logits_to_keep=1, cache=cache)[:, -1]
    assert cache.length == 12
    for t, logits in cached.items():
        torch.testing.assert_close(logits, model(ids[:, :t + 1], logits_to_keep=1)[:, -1],
                                   atol=1e-5, rtol=1e-5)


def test_a_second_multi_token_input_is_refused(model):
    cache = model.new_cache(12)
    ids = torch.zeros(1, 3, dtype=torch.long)
    model(ids, cache=cache)
    with pytest.raises(ValueError, match="one token"):
        model(ids, cache=cache)


def test_a_full_cache_is_refused(model):
    with pytest.raises(ValueError, match="full"):
        model(torch.zeros(1, 5, dtype=torch.long), cache=model.new_cache(4))


def test_cache_size_counts_only_kv_heads(model):
    assert model.new_cache(10).nbytes() == 2 * CFG.num_layers * CFG.num_kv_heads * 10 * CFG.head_dim * 4

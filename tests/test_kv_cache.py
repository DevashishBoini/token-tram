"""Cached decoding must match the full forward. Tiny random model on CPU."""

import pytest
import torch

from impl.config import ModelConfig
from impl.kv_cache import Chunk, Decode, Prefill
from impl.models.qwen3 import Qwen3ForCausalLM

CFG = ModelConfig(architecture="Qwen3ForCausalLM", vocab_size=50, hidden_size=32, intermediate_size=64,
                  num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, max_position_embeddings=64,
                  rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3ForCausalLM(CFG).eval()


@torch.no_grad()
def test_a_padded_batch_decoded_with_the_cache_matches_each_request_alone(model):
    generator = torch.Generator().manual_seed(2)
    prompts = [torch.randint(0, CFG.vocab_size, (n,), generator=generator) for n in (3, 7, 5)]
    cache = model.new_cache(4, 16)
    ids = torch.zeros(3, 7, dtype=torch.long)
    for row, p in enumerate(prompts):
        ids[row, :len(p)] = p
    last = torch.tensor([2, 6, 4])
    logits = model(ids, cache=Prefill(cache, 0, 3, 7, "cpu"), last=last)[:, 0]
    for step in range(5):
        for row, p in enumerate(prompts):
            alone = model(p[None])[0, -1]
            torch.testing.assert_close(logits[row], alone, atol=1e-5, rtol=1e-5)
        new = logits.argmax(-1)
        lengths = [len(p) for p in prompts]
        prompts = [torch.cat([p, new[row:row + 1]]) for row, p in enumerate(prompts)]
        logits = model(new[:, None], cache=Decode(cache, lengths, "cpu"))[:, -1]


def test_a_full_cache_is_refused(model):
    with pytest.raises(ValueError, match="full"):
        Prefill(model.new_cache(1, 4), 0, 1, 5, "cpu")
    with pytest.raises(ValueError, match="full"):
        Decode(model.new_cache(1, 4), [4], "cpu")


def test_cache_size_counts_only_kv_heads(model):
    assert model.new_cache(3, 10).nbytes() == 2 * CFG.num_layers * CFG.num_kv_heads * 3 * 10 * CFG.head_dim * 4


@torch.no_grad()
def test_a_prompt_prefilled_in_pieces_matches_the_whole_prompt(model):
    generator = torch.Generator().manual_seed(4)
    prompt = torch.randint(0, CFG.vocab_size, (11,), generator=generator)
    whole = model(prompt[None])[0, -1]
    cache = model.new_cache(2, 16)
    # the first piece goes in row 1 as a Prefill (next to nothing else), the rest as Chunks
    model(prompt[None, :4], cache=Prefill(cache, 1, 1, 4, "cpu"), last=torch.tensor([3]))
    model(prompt[None, 4:9], cache=Chunk(cache, 1, 4, 5, "cpu"), last=torch.tensor([4]))
    logits = model(prompt[None, 9:], cache=Chunk(cache, 1, 9, 2, "cpu"), last=torch.tensor([1]))[0, 0]
    torch.testing.assert_close(logits, whole, atol=1e-5, rtol=1e-5)


def test_a_chunk_past_the_end_of_the_row_is_refused(model):
    with pytest.raises(ValueError, match="full"):
        Chunk(model.new_cache(1, 8), 0, 6, 3, "cpu")

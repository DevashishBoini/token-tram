"""Sampler tests on synthetic logits. No model needed."""

import pytest
import torch

from impl.sampling import sample_token


def logits_from_probs(probs: list[float]) -> torch.Tensor:
    return torch.log(torch.tensor(probs, dtype=torch.float32))


def draws(logits: torch.Tensor, n: int, **kwargs) -> list[int]:
    gen = torch.Generator().manual_seed(0)
    return [sample_token(logits, generator=gen, **kwargs) for _ in range(n)]


def test_temperature_zero_is_argmax():
    logits = torch.tensor([0.1, 2.0, -1.0, 0.5])
    assert set(draws(logits, 50, temperature=0.0)) == {1}


def test_top_k_one_is_argmax_even_at_high_temperature():
    logits = torch.tensor([0.1, 2.0, -1.0, 0.5])
    assert set(draws(logits, 200, temperature=5.0, top_k=1)) == {1}


def test_top_k_only_returns_the_k_largest():
    logits = torch.tensor([0.0, 3.0, 2.0, -1.0, 1.0])  # top 2 are indices 1 and 2
    assert set(draws(logits, 500, temperature=1.0, top_k=2)) <= {1, 2}


def test_top_p_keeps_only_the_nucleus():
    logits = logits_from_probs([0.6, 0.3, 0.1])
    # top_p=0.5: token 0 alone already reaches 0.5
    assert set(draws(logits, 300, temperature=1.0, top_p=0.5)) == {0}
    # top_p=0.7: tokens 0 and 1 are needed (0.6 < 0.7), token 2 is not
    assert set(draws(logits, 300, temperature=1.0, top_p=0.7)) == {0, 1}


def test_sampled_frequencies_match_probabilities():
    probs = [0.5, 0.3, 0.2]
    counts = [0, 0, 0]
    for tok in draws(logits_from_probs(probs), 20000, temperature=1.0):
        counts[tok] += 1
    for p, c in zip(probs, counts):
        assert abs(c / 20000 - p) < 0.02


def test_same_seed_gives_same_tokens():
    logits = torch.randn(1000)
    a = draws(logits, 50, temperature=0.8, top_k=20, top_p=0.9)
    b = draws(logits, 50, temperature=0.8, top_k=20, top_p=0.9)
    assert a == b


def test_top_k_larger_than_the_vocabulary_keeps_everything():
    logits = torch.tensor([0.1, 2.0, -1.0, 0.5])
    assert set(draws(logits, 100, temperature=1.0, top_k=1000)) <= {0, 1, 2, 3}


def test_near_zero_temperature_is_argmax():
    logits = torch.tensor([0.1, 2.0, -1.0, 0.5])
    assert set(draws(logits, 20, temperature=1e-45)) == {1}


@pytest.mark.parametrize("kwargs", [{"top_p": 0.0}, {"top_p": 1.5}])
def test_invalid_top_p_is_rejected_by_generate(kwargs):
    from impl.generate import generate

    with pytest.raises(ValueError):
        generate(None, torch.tensor([[1]]), 1, **kwargs)

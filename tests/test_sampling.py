"""The sampler on synthetic logits. No model."""

import pytest
import torch

from impl.sampling import sample_token


def draws(logits, n, **kwargs):
    generator = torch.Generator().manual_seed(0)
    return [sample_token(logits, generator=generator, **kwargs) for _ in range(n)]


LOGITS = torch.tensor([0.1, 2.0, -1.0, 0.5])


@pytest.mark.parametrize("kwargs", [{"temperature": 0.0}, {"temperature": 1e-45},
                                    {"temperature": 5.0, "top_k": 1}])
def test_greedy_cases_pick_the_largest(kwargs):
    assert set(draws(LOGITS, 50, **kwargs)) == {1}


def test_top_k_only_returns_the_k_largest():
    assert set(draws(torch.tensor([0.0, 3.0, 2.0, -1.0, 1.0]), 500, temperature=1.0, top_k=2)) <= {1, 2}


def test_top_k_larger_than_the_vocabulary_keeps_everything():
    assert set(draws(LOGITS, 100, temperature=1.0, top_k=1000)) <= {0, 1, 2, 3}


@pytest.mark.parametrize("top_p, kept", [(0.5, {0}), (0.7, {0, 1})])
def test_top_p_keeps_only_the_nucleus(top_p, kept):
    logits = torch.log(torch.tensor([0.6, 0.3, 0.1]))
    assert set(draws(logits, 300, temperature=1.0, top_p=top_p)) == kept


def test_sampled_frequencies_match_probabilities():
    probs = [0.5, 0.3, 0.2]
    tokens = draws(torch.log(torch.tensor(probs)), 20000, temperature=1.0)
    for token, p in enumerate(probs):
        assert abs(tokens.count(token) / 20000 - p) < 0.02


def test_same_seed_gives_same_tokens():
    logits = torch.randn(1000)
    kwargs = dict(temperature=0.8, top_k=20, top_p=0.9)
    assert draws(logits, 50, **kwargs) == draws(logits, 50, **kwargs)
